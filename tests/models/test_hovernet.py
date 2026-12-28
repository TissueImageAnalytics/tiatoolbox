"""Unit test package for HoVerNet."""

from collections import OrderedDict
from collections.abc import Callable

import numpy as np
import pytest
import torch
from torch import nn

from tiatoolbox.models import HoVerNet
from tiatoolbox.models.architecture import fetch_pretrained_weights
from tiatoolbox.models.architecture.hovernet import (
    DenseBlock,
    ResidualBlock,
    TFSamepaddingLayer,
)
from tiatoolbox.utils.misc import select_device
from tiatoolbox.wsicore.wsireader import WSIReader


def test_functionality(remote_sample: Callable) -> None:
    """Functionality test."""
    sample_wsi = str(remote_sample("wsi1_2k_2k_svs"))
    reader = WSIReader.open(sample_wsi)

    # * test fast mode (architecture used in PanNuke paper)
    patch = reader.read_bounds(
        (0, 0, 256, 256),
        resolution=0.25,
        units="mpp",
        coord_space="resolution",
    )
    batch = torch.from_numpy(patch)[None]
    model = HoVerNet(num_types=6, mode="fast")
    weights_path = fetch_pretrained_weights("hovernet_fast-pannuke")
    pretrained = torch.load(weights_path)
    model.load_state_dict(pretrained)
    output = model.infer_batch(model, batch, device=select_device(on_gpu=False))
    output = [v[0] for v in output]
    output = model.postproc(output, offset=(0, 0))
    assert len(output[0]["info_dict"]) > 0, "Must have some nuclei."

    # * test original mode on CoNSeP dataset (architecture used in HoVerNet paper)
    patch = reader.read_bounds(
        (0, 0, 270, 270),
        resolution=0.25,
        units="mpp",
        coord_space="resolution",
    )
    batch = torch.from_numpy(patch)[None]
    model = HoVerNet(num_types=5, mode="original")
    weights_path = fetch_pretrained_weights("hovernet_original-consep")
    pretrained = torch.load(weights_path)
    model.load_state_dict(pretrained)
    output = model.infer_batch(model, batch, device=select_device(on_gpu=False))
    output = [v[0] for v in output]
    output = model.postproc(output, offset=(0, 0))
    assert len(output[0]["info_dict"]) > 0, "Must have some nuclei."

    # test crash when providing exotic mode
    with pytest.raises(ValueError, match=r".*Invalid mode.*"):
        _ = HoVerNet(num_types=None, mode="super")


def test_unit_blocks() -> None:
    """Test for blocks within HoVerNet."""
    # padding
    model = nn.Sequential(TFSamepaddingLayer(7, 1), nn.Conv2d(3, 3, 7, 1, padding=0))
    sample = torch.rand((1, 3, 14, 14), dtype=torch.float32)
    output = model(sample)
    assert np.sum(output.shape - np.array([1, 3, 14, 14])) == 0, f"{output.shape}"

    # padding with stride and odd shape
    model = nn.Sequential(TFSamepaddingLayer(7, 2), nn.Conv2d(3, 3, 7, 2, padding=0))
    sample = torch.rand((1, 3, 15, 15), dtype=torch.float32)
    output = model(sample)
    assert np.sum(output.shape - np.array([1, 3, 8, 8])) == 0, f"{output.shape}"

    # *
    sample = torch.rand((1, 16, 15, 15), dtype=torch.float32)

    block = ResidualBlock(16, [1, 3, 1], [16, 16, 16], 3)

    assert block.shortcut is None
    output = block(sample)
    assert np.sum(output.shape - np.array([1, 16, 15, 15])) == 0, f"{output.shape}"

    block = ResidualBlock(16, [1, 3, 1], [16, 16, 32], 3)
    assert block.shortcut is not None
    output = block(sample)
    assert np.sum(output.shape - np.array([1, 32, 15, 15])) == 0, f"{output.shape}"

    block = DenseBlock(16, [1, 3], [16, 16], 3)
    output = block(sample)
    assert output.shape[1] == 16 * 4, f"{output.shape}"

    # test crash when providing exotic mode
    with pytest.raises(ValueError, match=r".*Unbalance Unit Info.*"):
        _ = DenseBlock(16, [1, 3, 1], [16, 16], 3)
    with pytest.raises(ValueError, match=r".*Unbalance Unit Info.*"):
        _ = ResidualBlock(16, [1, 3, 1], [16, 16], 3)


def test_get_instance_info() -> None:
    """Test instance info for touching nuclei and non-consecutive IDs."""
    pred_inst = np.zeros((12, 14), dtype=np.int32)
    pred_inst[1:5, 2:6] = 2
    # nucleus 5 touches nucleus 2 and lies partly within its bounding box
    pred_inst[4:9, 5:9] = 5
    # two pixels do not make a contour, so this one is skipped
    pred_inst[10, 11:13] = 7
    pred_type = np.zeros_like(pred_inst)
    pred_type[pred_inst == 2] = 1
    pred_type[pred_inst == 5] = 3
    pred_type[8, 5:9] = 4

    info = HoVerNet.get_instance_info(pred_inst, pred_type, offset=(100, 200))

    assert list(info) == [2, 5]
    assert info[2]["box"].tolist() == [102, 201, 106, 205]
    assert info[5]["box"].tolist() == [105, 204, 109, 209]
    # nucleus 2 loses its bottom right pixel to nucleus 5
    assert info[2]["centroid"] == pytest.approx([103.4, 202.4])
    assert info[5]["centroid"] == pytest.approx([106.5, 206.0])
    assert [105, 204] not in info[2]["contours"].tolist()
    assert info[5]["contours"].tolist() == [
        [105, 204],
        [105, 208],
        [108, 208],
        [108, 204],
    ]
    assert (info[2]["type"], info[5]["type"]) == (1, 3)
    assert info[2]["prob"] == pytest.approx(1.0)
    assert info[5]["prob"] == pytest.approx(0.8)


@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (8, 8)])
def test_get_instance_info_no_nuclei(shape: tuple[int, int]) -> None:
    """Test instance info for empty tiles and tiles with only background."""
    assert HoVerNet.get_instance_info(np.zeros(shape, dtype=np.int32)) == {}


def test_hovernet_postproc_empty_instances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test HoVerNet postproc when no nuclei are detected."""
    model = HoVerNet()

    def _fake_proc_np_hv(
        np_map: np.ndarray,
        hv_map: np.ndarray,
        scale_factor: float = 1,
    ) -> np.ndarray:
        """Return an empty instance map."""
        _ = np_map, hv_map, scale_factor

        return np.zeros(
            (8, 8),
            dtype=np.int32,
        )

    monkeypatch.setattr(
        HoVerNet,
        "_proc_np_hv",
        staticmethod(_fake_proc_np_hv),
    )

    def _fake_get_instance_info_empty(
        pred_inst: np.ndarray,
        pred_type: np.ndarray | None = None,
        offset: tuple[int, int] = (0, 0),
    ) -> dict[int, dict]:
        """Return an empty instance dictionary."""
        _ = pred_inst, pred_type, offset

        return {}

    monkeypatch.setattr(
        HoVerNet,
        "get_instance_info",
        staticmethod(_fake_get_instance_info_empty),
    )

    raw_maps = (
        np.zeros((8, 8, 1), dtype=np.float32),
        np.zeros((8, 8, 2), dtype=np.float32),
    )

    output = model.postproc(raw_maps)

    nuclei_seg = output[0]

    assert nuclei_seg["task_type"] == "nuclei_segmentation"

    info_dict = nuclei_seg["info_dict"]

    assert info_dict["box"].size == 0
    assert info_dict["centroid"].size == 0
    assert info_dict["contours"].size == 0
    assert info_dict["prob"].size == 0
    assert info_dict["type"].size == 0


def test_hovernet_postproc_with_instances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test HoVerNet postproc with detected instances."""
    model = HoVerNet()

    def _fake_proc_np_hv(
        np_map: np.ndarray,
        hv_map: np.ndarray,
        scale_factor: float = 1,
    ) -> np.ndarray:
        """Return an empty instance map."""
        _ = np_map, hv_map, scale_factor

        return np.zeros(
            (8, 8),
            dtype=np.int32,
        )

    monkeypatch.setattr(
        HoVerNet,
        "_proc_np_hv",
        staticmethod(_fake_proc_np_hv),
    )

    def _fake_get_instance_info(
        pred_inst: np.ndarray,
        pred_type: np.ndarray | None = None,
        offset: tuple[int, int] = (0, 0),
    ) -> dict[int, dict]:
        """Return a single nucleus instance."""
        _ = pred_inst, pred_type, offset

        return {
            1: {
                "box": np.array([0, 0, 2, 2]),
                "centroid": np.array([1.0, 1.0]),
                "contours": np.array([[0, 0], [1, 1]]),
                "prob": 0.95,
                "type": 1,
            },
        }

    monkeypatch.setattr(
        HoVerNet,
        "get_instance_info",
        staticmethod(_fake_get_instance_info),
    )

    raw_maps = (
        np.zeros((2, 2, 1), dtype=np.float32),
        np.zeros((2, 2, 2), dtype=np.float32),
    )

    output = model.postproc(raw_maps)

    nuclei_seg = output[0]

    assert nuclei_seg["task_type"] == "nuclei_segmentation"
    assert len(nuclei_seg["info_dict"]["box"]) == 1


def test_hovernet_postproc_with_type_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test HoVerNet postproc when a type map is supplied."""
    model = HoVerNet(num_types=5)

    called = {"has_type_map": False}

    def _fake_get_instance_info(
        pred_inst: np.ndarray,
        pred_type: np.ndarray | None = None,
        offset: tuple[int, int] = (0, 0),
    ) -> dict[int, dict]:
        """Fake _get_instance_info method."""
        _ = pred_inst, offset
        called["has_type_map"] = pred_type is not None
        return {}

    def _fake_proc_np_hv(
        np_map: np.ndarray,
        hv_map: np.ndarray,
        scale_factor: float = 1,
    ) -> np.ndarray:
        """Return an empty instance map."""
        _ = np_map, hv_map, scale_factor

        return np.zeros(
            (8, 8),
            dtype=np.int32,
        )

    monkeypatch.setattr(
        HoVerNet,
        "_proc_np_hv",
        staticmethod(_fake_proc_np_hv),
    )

    monkeypatch.setattr(
        HoVerNet,
        "get_instance_info",
        staticmethod(_fake_get_instance_info),
    )

    output = model.postproc(
        (
            np.zeros((4, 4, 1), dtype=np.float32),
            np.zeros((4, 4, 2), dtype=np.float32),
            np.zeros((4, 4, 1), dtype=np.uint8),
        ),
    )

    assert len(output) == 1
    assert called["has_type_map"] is True


class FakeHoVerNetNoTp(nn.Module):
    """Fake HoVerNet returning only np and hv heads."""

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        """Return fake outputs."""
        _ = self
        batch_size = x.shape[0]

        return OrderedDict(
            {
                "np": torch.zeros(
                    (batch_size, 2, 8, 8),
                    dtype=torch.float32,
                ),
                "hv": torch.zeros(
                    (batch_size, 2, 8, 8),
                    dtype=torch.float32,
                ),
            },
        )


class FakeHoVerNetWithTp(nn.Module):
    """Fake HoVerNet returning np, hv and tp heads."""

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        """Return fake outputs."""
        _ = self
        batch_size = x.shape[0]

        return OrderedDict(
            {
                "np": torch.zeros(
                    (batch_size, 2, 8, 8),
                    dtype=torch.float32,
                ),
                "hv": torch.zeros(
                    (batch_size, 2, 8, 8),
                    dtype=torch.float32,
                ),
                "tp": torch.zeros(
                    (batch_size, 3, 8, 8),
                    dtype=torch.float32,
                ),
            },
        )


@pytest.mark.parametrize(
    ("model_cls", "expected_heads"),
    [
        (FakeHoVerNetNoTp, 2),
        (FakeHoVerNetWithTp, 3),
    ],
)
def test_hovernet_infer_batch_return_heads(
    model_cls: type[nn.Module],
    expected_heads: int,
) -> None:
    """Test infer_batch returns the correct number of output heads."""
    model = model_cls()

    batch_data = torch.zeros(
        (2, 8, 8, 3),
        dtype=torch.float32,
    )

    output = HoVerNet.infer_batch(
        model=model,
        batch_data=batch_data,
        device="cpu",
    )

    assert isinstance(output, tuple)
    assert len(output) == expected_heads

    np_map = output[0]
    hv_map = output[1]

    assert isinstance(np_map, np.ndarray)
    assert isinstance(hv_map, np.ndarray)

    assert np_map.shape == (2, 8, 8, 1)
    assert hv_map.shape == (2, 8, 8, 2)

    if expected_heads == 3:
        tp_map = output[2]

        assert isinstance(tp_map, np.ndarray)
        assert tp_map.shape == (2, 8, 8, 1)
