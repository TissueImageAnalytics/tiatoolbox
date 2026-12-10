"""Define the C-LiTE cell-level foundation model.

C-LiTE is a lightweight (~22M parameters), cell-centric foundation model for
H&E histopathology. It is a ViT-5-S encoder with 4x4 patch tokens, RMSNorm,
QK-norm, LayerScale, 2D rotary position embeddings (RoPE) and register tokens,
pre-trained with DINOv2-style self-supervision on nucleus-centred 64x64 cell
crops at 0.5 mpp.

"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from tiatoolbox.models.models_abc import ModelABC

if TYPE_CHECKING:  # pragma: no cover
    from pathlib import Path

#: ImageNet normalisation used when C-LiTE was pre-trained.
CLITE_MEAN = (0.485, 0.456, 0.406)
CLITE_STD = (0.229, 0.224, 0.225)

#: Feature types returned by :meth:`CLiTE.forward`.
FEATURE_MODES = ("cls", "cls+patchmean")

#: Prefixes of self-supervised training heads that are not part of the backbone.
_HEAD_PREFIXES = (
    "dino_head",
    "ibot_head",
    "gram_teacher",
    "contrastive_head",
    "head.",
)


class RMSNorm(nn.Module):
    """Root-mean-square layer normalisation.

    Args:
        dim (int):
            Size of the last dimension of the input.
        eps (float):
            Small value added to the denominator for numerical stability.

    """

    def __init__(self: RMSNorm, dim: int, eps: float = 1e-6) -> None:
        """Initialize :class:`RMSNorm`."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self: RMSNorm, x: torch.Tensor) -> torch.Tensor:
        """Normalise the last dimension of `x`."""
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * x.to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Map (x0, x1, x2, x3, ...) to (-x1, x0, -x3, x2, ...)."""
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def rope_freqs(dim: int, theta: float) -> torch.Tensor:
    """Return the frequencies of a rotary embedding."""
    return 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))


class VisionRotaryEmbedding(nn.Module):
    """2D rotary position embedding for a square grid of tokens.

    Args:
        dim (int):
            Half of the attention head dimension.
        pt_seq_len (int):
            Grid size used during pre-training; positions are rescaled to it.
        theta (float):
            Base of the rotary frequencies.

    """

    def __init__(
        self: VisionRotaryEmbedding,
        dim: int,
        pt_seq_len: int,
        theta: float = 10000,
    ) -> None:
        """Initialize :class:`VisionRotaryEmbedding`."""
        super().__init__()
        self.pt_seq_len = pt_seq_len
        self.register_buffer("freqs", rope_freqs(dim, theta))
        self._cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def _cos_sin(
        self: VisionRotaryEmbedding,
        n: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (and cache) the cos/sin tables for an n x n grid."""
        key = (n, device, dtype)
        if key not in self._cache:
            self._cache[key] = self._build_cos_sin(n, device, dtype)
        return self._cache[key]

    # The tables are cached, so they must not be inference tensors: those
    # cannot be reused later in a forward pass that tracks gradients.
    @torch.inference_mode(mode=False)
    @torch.no_grad()
    def _build_cos_sin(
        self: VisionRotaryEmbedding,
        n: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the cos/sin tables for an n x n grid."""
        t = torch.arange(n, device=device) / n * self.pt_seq_len
        f = torch.outer(t, self.freqs.to(device)).repeat_interleave(2, dim=-1)
        f = torch.cat(
            [f[:, None, :].expand(n, n, -1), f[None, :, :].expand(n, n, -1)],
            dim=-1,
        )
        f = f.reshape(n * n, 1, -1)  # (n*n, 1, head_dim)
        return f.cos().to(dtype), f.sin().to(dtype)

    def forward(self: VisionRotaryEmbedding, x: torch.Tensor) -> torch.Tensor:
        """Rotate `x` of shape (B, n*n, heads, head_dim)."""
        n = math.isqrt(x.shape[1])
        if n * n != x.shape[1]:
            msg = f"RoPE expects a square token grid, got {x.shape[1]} tokens."
            raise ValueError(msg)
        cos, sin = self._cos_sin(n, x.device, x.dtype)
        return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    """Multi-head self-attention with QK-norm, RoPE and optional gating.

    The token layout is ``[CLS, patch tokens..., register tokens...]``. The CLS
    token is not rotated; patch tokens and register tokens use separate RoPE
    tables.

    """

    def __init__(
        self: Attention,
        dim: int,
        num_heads: int,
        rope_pt_seq_len: int,
        rope_reg_size: int,
        num_registers: int,
        reg_theta: float,
        *,
        qkv_bias: bool = False,
        use_rope: bool = True,
        gating_type: str | None = None,
    ) -> None:
        """Initialize :class:`Attention`."""
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.num_registers = num_registers
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.rope = (
            VisionRotaryEmbedding(head_dim // 2, rope_pt_seq_len) if use_rope else None
        )
        self.rope_reg = (
            VisionRotaryEmbedding(head_dim // 2, rope_reg_size, theta=reg_theta)
            if rope_reg_size > 0
            else None
        )
        if gating_type not in (None, "headwise", "elementwise"):
            msg = f"Unknown gating_type `{gating_type}`."
            raise ValueError(msg)
        self.gating_type = gating_type
        if gating_type is not None:
            self.gate_proj = nn.Linear(
                dim, num_heads if gating_type == "headwise" else dim
            )

    def forward(self: Attention, x: torch.Tensor) -> torch.Tensor:
        """Apply self-attention to the token sequence."""
        x_in = x
        b, n, c = x.shape
        r = n - self.num_registers
        q, k, v = (
            self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).unbind(2)
        )
        dtype = q.dtype
        q, k = self.q_norm(q).to(dtype), self.k_norm(k).to(dtype)
        if self.rope is not None:  # CLS token is not rotated
            q = torch.cat((q[:, :1], self.rope(q[:, 1:r]), q[:, r:]), dim=1)
            k = torch.cat((k[:, :1], self.rope(k[:, 1:r]), k[:, r:]), dim=1)
        if self.rope_reg is not None:
            q = torch.cat((q[:, :r], self.rope_reg(q[:, r:])), dim=1)
            k = torch.cat((k[:, :r], self.rope_reg(k[:, r:])), dim=1)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        x = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        x = x.transpose(1, 2).reshape(b, n, c)
        if self.gating_type is not None:
            g = torch.sigmoid(self.gate_proj(x_in))
            if self.gating_type == "headwise":
                g = g.repeat_interleave(c // self.num_heads, dim=-1)
            x = x * g
        return self.proj(x)


class Mlp(nn.Module):
    """Two-layer feed-forward network with GELU."""

    def __init__(self: Mlp, dim: int, hidden: int) -> None:
        """Initialize :class:`Mlp`."""
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self: Mlp, x: torch.Tensor) -> torch.Tensor:
        """Apply the MLP."""
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    """Transformer block with RMSNorm and LayerScale."""

    def __init__(self: Block, dim: int, mlp_hidden: int, **attn_kwargs: Any) -> None:  # noqa: ANN401
        """Initialize :class:`Block`."""
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = Attention(dim, **attn_kwargs)
        self.norm2 = RMSNorm(dim)
        self.mlp = Mlp(dim, mlp_hidden)
        self.gamma_1 = nn.Parameter(1e-4 * torch.ones(dim))
        self.gamma_2 = nn.Parameter(1e-4 * torch.ones(dim))

    def forward(self: Block, x: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        x = x + self.gamma_1 * self.attn(self.norm1(x))
        return x + self.gamma_2 * self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    """Split an image into patches and project each patch to a token."""

    def __init__(self: PatchEmbed, patch_size: int, embed_dim: int) -> None:
        """Initialize :class:`PatchEmbed`."""
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self: PatchEmbed, x: torch.Tensor) -> torch.Tensor:
        """Return tokens of shape (B, N, embed_dim)."""
        return self.proj(x).flatten(2).transpose(1, 2)


class CLiTE(ModelABC):
    """C-LiTE: a lightweight cell-level foundation model.

    The default arguments build the released ViT-5-S encoder (4x4 patches,
    384-d embeddings, 12 blocks, 6 heads, 4 register tokens). The model
    expects square, nucleus-centred cell crops at 0.5 mpp, normally 64x64
    pixels, which give a 16x16 grid of patch tokens.

    Args:
        patch_size (int):
            Size of the square patch tokens.
        embed_dim (int):
            Token embedding size.
        depth (int):
            Number of transformer blocks.
        num_heads (int):
            Number of attention heads.
        pos_grid (int):
            Side length of the learned position-embedding grid.
        num_registers (int):
            Number of register tokens. Must be a square number.
        mlp_hidden (int):
            Hidden size of the MLP in each block.
        qkv_bias (bool):
            Whether the QKV projection has a bias.
        rope_pt_seq_len (int):
            Token grid size used for RoPE during pre-training.
        use_rope (bool):
            Whether to apply RoPE to the patch tokens.
        reg_theta (float):
            RoPE base for the register tokens.
        gating_type (str | None):
            ``None``, ``"headwise"`` or ``"elementwise"`` attention gating.
        feature_mode (str):
            ``"cls"`` returns the final CLS token; ``"cls+patchmean"``
            concatenates it with the mean of the patch tokens.

    Examples:
        >>> from tiatoolbox.models.architecture import get_pretrained_model
        >>> model, ioconfig = get_pretrained_model("c-lite")
        >>> # or with weights of your own
        >>> model = CLiTE()
        >>> model.load_state_dict(torch.load("clite.pth"))
        >>> features = model(torch.rand(8, 3, 64, 64))  # normalised NCHW
        >>> features.shape
        torch.Size([8, 384])

    """

    def __init__(  # noqa: PLR0913
        self: CLiTE,
        patch_size: int = 4,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        pos_grid: int = 56,
        num_registers: int = 4,
        mlp_hidden: int = 1536,
        *,
        qkv_bias: bool = False,
        rope_pt_seq_len: int = 14,
        use_rope: bool = True,
        reg_theta: float = 100,
        gating_type: str | None = None,
        feature_mode: str = "cls",
    ) -> None:
        """Initialize :class:`CLiTE`."""
        super().__init__()
        if feature_mode not in FEATURE_MODES:
            msg = f"feature_mode must be one of {FEATURE_MODES}, got `{feature_mode}`."
            raise ValueError(msg)
        rope_reg_size = math.isqrt(num_registers)
        if rope_reg_size**2 != num_registers:
            msg = "num_registers must be a square number."
            raise ValueError(msg)

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_registers = num_registers
        self.feature_mode = feature_mode

        self.patch_embed = PatchEmbed(patch_size, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.reg_token = (
            nn.Parameter(torch.zeros(1, num_registers, embed_dim))
            if num_registers
            else None
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, pos_grid * pos_grid, embed_dim))
        # Only used during masked pre-training (iBOT); kept so that
        # released checkpoints load with `strict=True`.
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        self.blocks = nn.ModuleList(
            [
                Block(
                    embed_dim,
                    mlp_hidden,
                    num_heads=num_heads,
                    qkv_bias=qkv_bias,
                    rope_pt_seq_len=rope_pt_seq_len,
                    rope_reg_size=rope_reg_size,
                    num_registers=num_registers,
                    reg_theta=reg_theta,
                    use_rope=use_rope,
                    gating_type=gating_type,
                )
                for _ in range(depth)
            ]
        )
        self.norm = RMSNorm(embed_dim)

    @property
    def feature_dim(self: CLiTE) -> int:
        """Length of the feature vector returned by :meth:`forward`."""
        return self.embed_dim * (2 if self.feature_mode == "cls+patchmean" else 1)

    def interpolate_pos_encoding(self: CLiTE, h: int, w: int) -> torch.Tensor:
        """Resize the learned position embeddings to an (h, w) input."""
        n, dim = self.pos_embed.shape[1:]
        gh, gw = h // self.patch_size, w // self.patch_size
        g = math.isqrt(n)
        if gh == gw == g:
            return self.pos_embed
        pe = self.pos_embed.reshape(1, g, g, dim).permute(0, 3, 1, 2)
        pe = F.interpolate(
            pe.float(), size=(gh, gw), mode="bicubic", align_corners=False
        ).to(self.pos_embed.dtype)
        return pe.permute(0, 2, 3, 1).reshape(1, -1, dim)

    def forward_features(self: CLiTE, imgs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the final-norm CLS, patch and register tokens.

        Args:
            imgs (torch.Tensor):
                Normalised images in NCHW layout. Height and width must be
                equal and divisible by `patch_size`.

        Returns:
            dict:
                ``"cls"`` of shape (B, D), ``"patch"`` of shape (B, N, D) and
                ``"reg"`` of shape (B, R, D).

        """
        b, _, h, w = imgs.shape
        if h != w or h % self.patch_size:
            msg = (
                f"C-LiTE expects square inputs divisible by {self.patch_size}, "
                f"got {h}x{w}."
            )
            raise ValueError(msg)
        x = self.patch_embed(imgs)
        x = x + self.interpolate_pos_encoding(h, w)
        x = torch.cat((self.cls_token.expand(b, -1, -1), x), dim=1)
        if self.reg_token is not None:
            x = torch.cat((x, self.reg_token.expand(b, -1, -1)), dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        end = x.shape[1] - self.num_registers
        return {"cls": x[:, 0], "patch": x[:, 1:end], "reg": x[:, end:]}

    # pylint: disable=W0221
    # because abc is generic, this is actual definition
    def forward(self: CLiTE, imgs: torch.Tensor) -> torch.Tensor:
        """Return one feature vector per image according to `feature_mode`."""
        out = self.forward_features(imgs)
        if self.feature_mode == "cls+patchmean":
            return torch.cat([out["cls"], out["patch"].mean(1)], dim=-1)
        return out["cls"]

    @staticmethod
    def preproc(image: np.ndarray) -> np.ndarray:
        """Normalise an RGB image (HWC, uint8 or [0, 255]) for C-LiTE."""
        image = np.asarray(image, dtype=np.float32) / 255.0
        mean = np.asarray(CLITE_MEAN, dtype=np.float32)
        std = np.asarray(CLITE_STD, dtype=np.float32)
        return (image - mean) / std

    @staticmethod
    def postproc(image: np.ndarray) -> np.ndarray:
        """Return the features unchanged."""
        return image

    @staticmethod
    def infer_batch(
        model: nn.Module,
        batch_data: torch.Tensor,
        device: str,
    ) -> list[np.ndarray]:
        """Run inference on an input batch.

        Args:
            model (nn.Module):
                A :class:`CLiTE` model.
            batch_data (torch.Tensor):
                A batch of pre-processed images in NHWC layout, as produced
                by a `torch.utils.data.DataLoader` with :meth:`preproc`.
            device (str):
                Device on which to run the model.

        Returns:
            list[np.ndarray]:
                A single array of features of shape (B, feature_dim).

        """
        imgs = batch_data.to(device=device, dtype=torch.float32)
        imgs = imgs.permute(0, 3, 1, 2).contiguous()  # NHWC -> NCHW
        with torch.inference_mode():
            output = model(imgs)
        return [output.cpu().numpy()]

    def load_state_dict(  # type: ignore[override]
        self: CLiTE,
        state_dict: dict,
        strict: bool = True,  # noqa: FBT001, FBT002
        assign: bool = False,  # noqa: FBT001, FBT002
    ) -> nn.modules.module._IncompatibleKeys:
        """Load weights from a plain state dict or a C-LiTE training checkpoint.

        Training checkpoints (e.g. ``{"teacher": {"backbone.<name>": ...}}``,
        as released) are unwrapped with :func:`extract_backbone_state_dict`,
        so they load directly, including through `get_pretrained_model`.
        The RoPE frequency buffers are fixed by the architecture; if a
        checkpoint does not include them, the model's own values are kept.

        """
        sd = extract_backbone_state_dict(dict(state_dict))
        for key, value in super().state_dict().items():
            if key.endswith(("attn.rope.freqs", "attn.rope_reg.freqs")):
                sd.setdefault(key, value)
        return super().load_state_dict(sd, strict=strict, assign=assign)

    @classmethod
    def from_state_dict(
        cls: type[CLiTE],
        state_dict: dict[str, torch.Tensor],
        **kwargs: Any,  # noqa: ANN401
    ) -> CLiTE:
        """Build a model whose architecture matches `state_dict` and load it.

        The embedding size, depth, number of heads, patch size, position grid,
        number of registers, MLP size, QKV bias and gating are read from the
        weights. `rope_pt_seq_len` and `reg_theta` cannot be inferred and use
        the defaults unless given in `kwargs`. `state_dict` may also be a
        training checkpoint.

        """
        sd = extract_backbone_state_dict(dict(state_dict))
        embed_dim = sd["cls_token"].shape[-1]
        head_dim = sd["blocks.0.attn.q_norm.weight"].shape[0]
        num_heads = embed_dim // head_dim
        gate_key = "blocks.0.attn.gate_proj.weight"
        if gate_key not in sd:
            gating_type = None
        elif sd[gate_key].shape[0] == num_heads:
            gating_type = "headwise"
        else:
            gating_type = "elementwise"
        n_pos = sd["pos_embed"].shape[1]
        pos_grid = math.isqrt(n_pos)
        if pos_grid**2 != n_pos:
            msg = "pos_embed grid must be square."
            raise ValueError(msg)
        config = {
            "patch_size": sd["patch_embed.proj.weight"].shape[-1],
            "embed_dim": embed_dim,
            "depth": 1
            + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks.")),
            "num_heads": num_heads,
            "pos_grid": pos_grid,
            "num_registers": sd["reg_token"].shape[1] if "reg_token" in sd else 0,
            "mlp_hidden": sd["blocks.0.mlp.fc1.weight"].shape[0],
            "qkv_bias": "blocks.0.attn.qkv.bias" in sd,
            "gating_type": gating_type,
        }
        config.update(kwargs)
        model = cls(**config)
        model.load_state_dict(sd, strict=True)
        return model


def extract_backbone_state_dict(checkpoint: dict) -> dict[str, torch.Tensor]:
    """Extract the C-LiTE backbone weights from a training checkpoint.

    Unwraps ``model``/``state_dict`` containers, prefers the EMA ``teacher``
    over the ``student``, strips ``backbone.``/``module.``/FSDP prefixes and
    drops the self-supervised projection heads.

    Args:
        checkpoint (dict):
            The loaded training checkpoint.

    Returns:
        dict:
            A state dict that loads into :class:`CLiTE` with `strict=True`.

    """
    sd = checkpoint
    for key in ("model", "state_dict"):
        if isinstance(sd.get(key), dict):
            sd = sd[key]
    if isinstance(sd.get("teacher"), dict):
        sd = sd["teacher"]
    elif isinstance(sd.get("student"), dict):
        sd = sd["student"]
    for prefix in ("teacher.backbone.", "student.backbone.", "backbone.", "module."):
        hits = {
            k[len(prefix) :].replace("_fsdp_wrapped_module.", ""): v
            for k, v in sd.items()
            if k.startswith(prefix)
        }
        if hits:
            sd = hits
            break
    return {k: v for k, v in sd.items() if not k.startswith(_HEAD_PREFIXES)}


def convert_training_checkpoint(
    src: str | Path,
    dst: str | Path,
    *,
    trusted: bool = False,
) -> dict[str, torch.Tensor]:
    """Convert a C-LiTE training checkpoint to a clean backbone state dict.

    Use this once to produce the weights file that is distributed with
    TIAToolbox. The output contains only tensors, so it can be loaded with
    ``torch.load(..., weights_only=True)``.

    Args:
        src (str | Path):
            Path to the training checkpoint.
        dst (str | Path):
            Where to save the backbone state dict.
        trusted (bool):
            Training checkpoints often store non-tensor objects (e.g. the
            training config), which need ``weights_only=False``. That runs
            pickled code, so only set this for files you trust.

    Returns:
        dict:
            The backbone state dict that was saved.

    """
    checkpoint = torch.load(src, map_location="cpu", weights_only=not trusted)
    sd = extract_backbone_state_dict(checkpoint)
    CLiTE.from_state_dict(sd)  # fail early if the weights do not match
    sd = {k: v.contiguous().clone() for k, v in sd.items()}
    torch.save(sd, dst)
    return sd
