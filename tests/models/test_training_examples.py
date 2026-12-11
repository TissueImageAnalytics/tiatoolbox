"""Exercise training notebook recipes without downloading data or training models."""

from __future__ import annotations

import json
import pickle
from contextlib import closing
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import Subset

from tiatoolbox.annotation import SQLiteStore
from tiatoolbox.models import training
from tiatoolbox.models.architecture.kongnet import KongNet
from tiatoolbox.models.dataset import predefined_preproc_func
from tiatoolbox.utils.misc import download_data
from tiatoolbox.wsicore.wsireader import WSIReader


def _cell_source(number: int, marker: str) -> str:
    """Select a recipe by its source text rather than a mutable cell index."""
    path = next(
        (Path(__file__).parents[2] / "examples" / "training-pipelines").glob(
            f"{number:02d}-*.ipynb"
        ),
        None,
    )
    assert path is not None, f"Missing training notebook {number}"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = next(
        (
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code" and marker in "".join(cell["source"])
        ),
        None,
    )
    assert source is not None, f"Missing recipe {marker!r} in {path.name}"
    return source


def _run_recipe(source: str, namespace: dict) -> None:
    """Execute only selected, trusted repository cells with synthetic inputs."""
    # Execute trusted repository cells to test the actual notebook recipes.
    exec(  # skipcq: PYL-W0122  # noqa: S102
        compile(source, "<training example>", "exec"), namespace
    )


def test_classification_example_keeps_validation_unaugmented(tmp_path: Path) -> None:
    """The example's split must not share the augmented training dataset."""
    image = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    for label in ("a", "b"):
        folder = tmp_path / label
        folder.mkdir()
        for index in range(5):
            Image.fromarray(image).save(folder / f"{index}.png")
    namespace = vars(training) | {
        "dataset_root": tmp_path,
        "kather_class_to_idx": {"a": 0, "b": 1},
        "Subset": Subset,
        "predefined_preproc_func": predefined_preproc_func,
    }
    _run_recipe(_cell_source(1, "augmented ="), namespace)
    train, val = namespace["train_dataset"], namespace["val_dataset"]
    assert train.dataset is not val.dataset
    assert train.dataset.samples is val.dataset.samples
    assert train.dataset.pair_transform is not None
    assert val.dataset.pair_transform is None
    assert train.dataset.preproc == val.dataset.preproc
    expected = val[0]["image"]
    val.dataset.set_epoch(3, 42)
    torch.testing.assert_close(val[0]["image"], expected)


def test_bcss_region_preserves_mask_at_saved_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The saved TIFF and store agree on labels, holes and boundary pixels."""
    monkeypatch.syspath_prepend(
        Path(__file__).parents[2] / "examples/training-pipelines"
    )
    convert_region = import_module("prepare_bcss").convert_region
    mask = np.zeros((65, 71), dtype=np.uint8)
    mask[:53, 3:62] = 1
    mask[10:42, 13:48] = 2
    mask[18:31, 19:32] = 0
    mask[23, 25] = 7
    name = "TCGA-A1-TEST-DX1_xmin10_ymin11"
    source_file = name + "_MPP-0.2500.png"
    rgb_path = tmp_path / source_file
    mask_path = tmp_path / "mask.png"
    Image.fromarray(np.repeat(mask[:, :, None], 3, axis=2)).save(rgb_path)
    Image.fromarray(mask).save(mask_path)
    (tmp_path / "images").mkdir()
    (tmp_path / "annotations").mkdir()
    labels = {1: "tumor", 2: "stroma", 7: "exclude"}
    convert_region(rgb_path, mask_path, tmp_path, labels)

    expected = mask[1::2, 1::2]
    h, w = expected.shape
    with closing(WSIReader.open(tmp_path / "images" / f"{name}.tif")) as reader:
        assert tuple(reader.info.slide_dimensions) == (w, h)
        np.testing.assert_allclose(reader.info.mpp, [0.5, 0.5])
    with closing(SQLiteStore(tmp_path / "annotations" / f"{name}.db")) as store:
        builder = training.MaskTargetBuilder(
            class_property="class", class_mapping={v: k for k, v in labels.items()}
        )
        restored = builder.create_target(
            store=store, patch_bounds=(0, 0, w, h), output_shape=(h, w)
        )
        assert {a.properties["code"] for a in store.values()} == set(labels)
    np.testing.assert_array_equal(restored, expected)


def test_bcss_split_keeps_held_out_sites_and_ignores_unlabelled_patches() -> None:
    """Check the tutorial's split after the coverage filter changes patch indices."""
    slides = [
        Path(f"TCGA-{case}-DX1.tif") for case in ("A2-0001", "OL-0002", "EW-0003")
    ]
    dataset = SimpleNamespace(
        sample_slide_indices=np.array([0, 0, 1, 1, 2]),
        compute_targets=lambda _: [255, 0, 1, 255, 2],
        with_transforms=lambda **_: [],
    )
    namespace = vars(training) | {
        "np": np,
        "Subset": Subset,
        "slides": slides,
        "dataset": dataset,
        "code_to_class": {1: 0, 2: 1, 3: 2},
        "ignore_index": 255,
    }
    _run_recipe(_cell_source(2, "validation_sites ="), namespace)
    np.testing.assert_array_equal(namespace["train_indices"], [1])
    np.testing.assert_array_equal(namespace["val_indices"], [2, 4])


def test_kongnet_example_uses_prepared_pannuke_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The download cell finds both folders inside the archive's top-level directory."""
    monkeypatch.chdir(tmp_path)
    cache_dir = tmp_path / "tmp"
    cache_dir.mkdir()
    with ZipFile(cache_dir / "pannuke_sample.zip", "w") as archive:
        archive.writestr("pannuke_sample/images/00001.png", b"patch")
        archive.writestr("pannuke_sample/annotations/00001.db", b"store")

    namespace = {"Path": Path, "download_data": download_data}
    _run_recipe(_cell_source(3, "pannuke_sample.zip"), namespace)
    assert (namespace["images_dir"] / "00001.png").read_bytes() == b"patch"
    assert (namespace["stores_dir"] / "00001.db").read_bytes() == b"store"


@pytest.mark.parametrize("num_samples", [2, 10, 2001])
def test_kongnet_example_splits_every_pair(
    monkeypatch: pytest.MonkeyPatch, num_samples: int
) -> None:
    """The demo splits all pairs into populated, disjoint train/val subsets."""
    monkeypatch.setattr(
        training.PatchAnnotationDataset,
        "from_dirs",
        lambda **_kwargs: range(num_samples),
    )
    namespace = vars(training) | {
        "images_dir": Path("images"),
        "stores_dir": Path("stores"),
        "KongNet": KongNet,
    }
    _run_recipe(_cell_source(3, "split_indices(len(dataset)"), namespace)
    train, val = namespace["train_indices"], namespace["val_indices"]
    assert len(train) > 0
    assert len(val) > 0
    assert not set(train) & set(val)
    assert sorted([*train, *val]) == list(range(num_samples))


def test_kongnet_example_heads_read_the_builder_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each dense head is named after a target and takes its head's channels."""
    monkeypatch.setattr(
        training.PatchAnnotationDataset,
        "from_dirs",
        lambda **_kwargs: range(20),
    )
    namespace = vars(training) | {
        "images_dir": Path("images"),
        "stores_dir": Path("stores"),
        "KongNet": KongNet,
    }
    _run_recipe(_cell_source(3, "split_indices(len(dataset)"), namespace)
    # Use the real slices without building the network or loading encoder weights.
    namespace["KongNet"] = lambda **kwargs: SimpleNamespace(
        head_slices=KongNet.head_slices.fget(SimpleNamespace(**kwargs))
    )
    _run_recipe(_cell_source(3, "StructuredDenseTask("), namespace)
    heads = namespace["task"].heads
    assert [head.name for head in heads] == list(namespace["target_builder"].builders)
    assert [head.name for head in heads] == [
        "neoplastic",
        "inflammatory",
        "connective",
        "dead",
        "epithelial",
    ]
    assert [head.channel_slice for head in heads] == [
        slice(start, start + 3) for start in range(0, 15, 3)
    ]
    assert namespace["model_kwargs"]["target_channels"] == [2, 5, 8, 11, 14]


def test_kongnet_example_augmentation_replays_seeds_in_workers() -> None:
    """The example's preset pair transform replays seeds after worker pickling."""
    preset = training.get_augmentation("heavy")
    assert "preproc=KongNet.preproc" in _cell_source(3, "from_dirs(")
    training_split = _cell_source(3, "with_transforms(")
    assert "with_transforms(pair_transform=train_augmentation)" in training_split
    # Round-trip only this locally constructed transform, as a worker would.
    worker_preset = pickle.loads(pickle.dumps(preset))  # noqa: S301
    image = np.random.default_rng(4).integers(0, 200, (16, 16, 3), dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.int64)
    mask[:5, :3] = 1
    changed = False
    for seed in range(8):
        preset.set_random_seed(seed)
        expected = preset(image, mask)
        worker_preset.set_random_seed(seed)
        actual = worker_preset(image, mask)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        changed |= not np.array_equal(actual[0], image)
    assert changed


def test_kongnet_example_counts_confidence_valued_peaks() -> None:
    """Counting respects the existing KongNet postproc confidence-map contract."""
    probabilities = np.zeros((32, 32, 1), np.float32)
    probabilities[8, 8, 0] = probabilities[24, 24, 0] = 0.6
    peaks = KongNet.postproc(
        SimpleNamespace(min_distance=2, threshold_abs=0.2, threshold_rel=None),
        probabilities,
    )
    namespace = {
        "np": np,
        "pd": pd,
        "Path": Path,
        "example_image_paths": [Path("patch.png")],
        "ordered_head_keys": ["nuclei"],
        "pred_peak_maps": peaks[None],
    }
    _run_recipe(_cell_source(3, "peak_count_rows ="), namespace)
    assert namespace["peak_count_rows"] == [{"patch": "patch", "nuclei": 2}]
