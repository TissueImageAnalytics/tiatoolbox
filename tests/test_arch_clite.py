"""Unit test package for the C-LiTE cell-level foundation model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from tiatoolbox.models.architecture import get_pretrained_model
from tiatoolbox.models.architecture.clite import (
    CLITE_MEAN,
    CLITE_STD,
    CLiTE,
    convert_training_checkpoint,
    extract_backbone_state_dict,
)
from tiatoolbox.models.engine.io_config import IOPatchPredictorConfig

if TYPE_CHECKING:
    from pathlib import Path

RNG = np.random.default_rng(0)
DEVICE = "cpu"

# Small configuration so the tests run quickly on CPU.
TINY = {
    "embed_dim": 32,
    "depth": 2,
    "num_heads": 2,
    "pos_grid": 8,
    "mlp_hidden": 64,
}


def _tiny(**kwargs: object) -> CLiTE:
    torch.manual_seed(0)
    model = CLiTE(**{**TINY, **kwargs})
    # LayerScale is initialised at 1e-4; make the blocks contribute.
    for blk in model.blocks:
        torch.nn.init.ones_(blk.gamma_1)
        torch.nn.init.ones_(blk.gamma_2)
    return model.eval()


def test_default_architecture() -> None:
    """The defaults build the released ViT-5-S encoder."""
    model = CLiTE().eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert 22e6 < n_params < 23e6
    assert model.feature_dim == 384
    out = model.forward_features(torch.rand(2, 3, 64, 64))
    assert out["cls"].shape == (2, 384)
    assert out["patch"].shape == (2, 16 * 16, 384)
    assert out["reg"].shape == (2, 4, 384)


def test_feature_modes() -> None:
    """`cls+patchmean` concatenates the CLS and mean patch tokens."""
    imgs = torch.rand(3, 3, 32, 32)
    cls_model = _tiny()
    both = _tiny(feature_mode="cls+patchmean")
    both.load_state_dict(cls_model.state_dict())
    f_cls = cls_model(imgs)
    f_both = both(imgs)
    assert f_cls.shape == (3, 32)
    assert f_both.shape == (3, both.feature_dim) == (3, 64)
    torch.testing.assert_close(f_both[:, :32], f_cls)
    patch_mean = cls_model.forward_features(imgs)["patch"].mean(1)
    torch.testing.assert_close(f_both[:, 32:], patch_mean)

    with pytest.raises(ValueError, match="feature_mode"):
        CLiTE(**TINY, feature_mode="mean")


@pytest.mark.parametrize("gating_type", [None, "headwise", "elementwise"])
def test_from_state_dict(gating_type: str | None) -> None:
    """The architecture is inferred from the weights, including gating."""
    model = _tiny(gating_type=gating_type, qkv_bias=True)
    rebuilt = CLiTE.from_state_dict(model.state_dict()).eval()
    assert rebuilt.blocks[0].attn.gating_type == gating_type
    imgs = torch.rand(2, 3, 32, 32)
    torch.testing.assert_close(rebuilt(imgs), model(imgs))


def test_input_validation() -> None:
    """Invalid configurations and input sizes raise clear errors."""
    with pytest.raises(ValueError, match="square number"):
        CLiTE(**TINY, num_registers=3)
    with pytest.raises(ValueError, match="gating_type"):
        CLiTE(**TINY, gating_type="tokenwise")
    model = _tiny()
    with pytest.raises(ValueError, match="square inputs"):
        model(torch.rand(1, 3, 32, 48))
    with pytest.raises(ValueError, match="square inputs"):
        model(torch.rand(1, 3, 30, 30))


def test_no_registers_and_no_rope() -> None:
    """The encoder also works without registers or RoPE."""
    model = _tiny(num_registers=0, use_rope=False)
    out = model.forward_features(torch.rand(2, 3, 32, 32))
    assert out["reg"].shape == (2, 0, 32)
    assert out["patch"].shape == (2, 64, 32)


def test_pos_embed_native_grid() -> None:
    """Position embeddings are only interpolated when the grid changes."""
    model = _tiny()
    native = model.interpolate_pos_encoding(32, 32)  # 8x8 grid == pos_grid
    assert native is model.pos_embed
    assert model.interpolate_pos_encoding(16, 16).shape == (1, 16, 32)


def test_preproc_and_infer_batch() -> None:
    """`infer_batch` takes pre-processed NHWC batches, as the engines do."""
    model = _tiny()
    images = RNG.integers(0, 256, size=(4, 32, 32, 3), dtype=np.uint8)
    pre = np.stack([CLiTE.preproc(img) for img in images])
    expected = (images / 255.0 - np.array(CLITE_MEAN)) / np.array(CLITE_STD)
    np.testing.assert_allclose(pre, expected, rtol=1e-5, atol=1e-5)
    assert pre.dtype == np.float32

    output = CLiTE.infer_batch(model, torch.from_numpy(pre), device=DEVICE)
    assert isinstance(output, list)
    assert len(output) == 1
    assert output[0].shape == (4, 32)
    nchw = torch.from_numpy(pre).permute(0, 3, 1, 2)
    np.testing.assert_allclose(
        output[0], model(nchw).detach().numpy(), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_array_equal(CLiTE.postproc(output[0]), output[0])


def test_extract_backbone_state_dict() -> None:
    """Training wrappers, prefixes and SSL heads are removed."""
    sd = _tiny().state_dict()
    ckpt = {
        "model": {
            "teacher": {
                **{f"backbone.{k}": v for k, v in sd.items()},
                "dino_head.mlp.0.weight": torch.zeros(1),
                "ibot_head.mlp.0.weight": torch.zeros(1),
            },
            "student": {f"backbone.{k}": torch.zeros_like(v) for k, v in sd.items()},
        },
        "epoch": 10,
    }
    clean = extract_backbone_state_dict(ckpt)
    assert clean.keys() == sd.keys()
    for k, v in sd.items():
        torch.testing.assert_close(clean[k], v)  # teacher, not student

    student_only = {
        "student": {f"module._fsdp_wrapped_module.{k}": v for k, v in sd.items()}
    }
    assert extract_backbone_state_dict(student_only).keys() == sd.keys()


def test_convert_and_get_pretrained_model(tmp_path: Path) -> None:
    """A converted checkpoint loads through `get_pretrained_model`."""
    sd = CLiTE().state_dict()
    src = tmp_path / "train.pth"
    dst = tmp_path / "clite.pth"
    torch.save({"teacher": {f"backbone.{k}": v for k, v in sd.items()}}, src)
    convert_training_checkpoint(src, dst)

    # The released file contains tensors only.
    loaded = torch.load(dst, map_location="cpu", weights_only=True)
    assert loaded.keys() == sd.keys()

    model, ioconfig = get_pretrained_model("c-lite", pretrained_weights=dst)
    assert isinstance(model, CLiTE)
    assert isinstance(ioconfig, IOPatchPredictorConfig)
    assert tuple(ioconfig.patch_input_shape) == (64, 64)
    assert ioconfig.input_resolutions[0] == {"resolution": 0.5, "units": "mpp"}
    # The engines pick up the model's own normalisation.
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    np.testing.assert_allclose(
        model.preproc_func(img)[0, 0], (1 - np.array(CLITE_MEAN)) / CLITE_STD
    )


def test_train_after_inference_mode() -> None:
    """Running under `inference_mode` first does not break later training."""
    model = _tiny()
    imgs = torch.rand(2, 3, 32, 32)
    with torch.inference_mode():
        model(imgs)
    model.train()
    model(imgs).sum().backward()
    assert model.cls_token.grad is not None


def test_load_training_checkpoint(tmp_path: Path) -> None:
    """The released training checkpoint loads as is, including via the registry.

    It has the layout ``{"teacher": {"backbone.<name>": ..., "dino_head...": ...}}``.
    """
    torch.manual_seed(1)
    reference = CLiTE().eval()
    sd = reference.state_dict()
    teacher = {f"backbone.{k}": v for k, v in sd.items()}
    teacher["dino_head.mlp.0.weight"] = torch.zeros(4, 4)
    teacher["ibot_head.mlp.0.weight"] = torch.zeros(4, 4)
    path = tmp_path / "c-lite.pth"
    torch.save({"teacher": teacher}, path)

    # Same call path as the downloaded weights: load_torch_model(strict=True)
    model, _ = get_pretrained_model("c-lite", pretrained_weights=path)
    imgs = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(model(imgs), reference(imgs))

    # RoPE buffers are optional in a checkpoint; the computed ones are kept.
    no_freqs = {k: v for k, v in sd.items() if not k.endswith(".freqs")}
    model = CLiTE()
    model.load_state_dict({"teacher": no_freqs})
    with torch.no_grad():
        torch.testing.assert_close(model.eval()(imgs), reference(imgs))

    # Anything else missing is still an error.
    del no_freqs["norm.weight"]
    with pytest.raises(RuntimeError, match=r"norm\.weight"):
        CLiTE().load_state_dict(no_freqs)
