# ruff: noqa: INP001 - Standalone companion to the training notebook.
"""Convert a RationAI/PanNuke Parquet fold to paired PNGs and annotation stores.

Install pyarrow alongside tiatoolbox, then run, for example,
`python convert_pannuke.py fold2-00000-of-00001.parquet tmp/pannuke --num-samples 2001`.
Omit `--num-samples` to convert the entire fold.
"""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from io import BytesIO
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from filelock import FileLock
from PIL import Image
from shapely import MultiLineString, Polygon, build_area
from skimage.measure import find_contours
from tqdm.auto import tqdm

from tiatoolbox.annotation import Annotation, SQLiteStore


def _nucleus_annotation(mask_bytes: bytes, label: str) -> Annotation:
    """Trace the outlines and holes of one nucleus in patch coordinates."""
    with Image.open(BytesIO(mask_bytes)) as mask:
        bounds = mask.getbbox()
        if bounds is None:
            msg = "A nucleus instance mask contains no foreground pixels."
            raise ValueError(msg)
        # Padding closes contours even for tiny or edge-touching nuclei.
        padded = np.pad(np.asarray(mask.crop(bounds), dtype=bool), 1)
    # Convert (row, column) in the padded crop to (x, y) in the original patch.
    offset = (bounds[0] - 1, bounds[1] - 1)
    # Target builders round vertices to integer pixels. Moving each ring just
    # inside its half-pixel outline breaks rounding ties for both shells and holes.
    rings = [
        Polygon(contour[:, ::-1] + offset).buffer(-0.001, join_style="mitre").exterior
        for contour in find_contours(padded, level=0.5)
    ]
    geometry = build_area(MultiLineString(rings)).simplify(0)
    return Annotation(geometry, {"class": label})


def convert_pannuke(
    parquet_path: Path, output_dir: Path, *, num_samples: int | None = None
) -> tuple[Path, Path]:
    """Convert all rows or a reproducible sample and return the two paired folders."""
    sample_name = "all" if num_samples is None else f"sample-{num_samples}"
    root = output_dir / f"{parquet_path.stem}-{sample_name}"
    images_dir, stores_dir = root / "images", root / "annotations"
    output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(root.with_suffix(".lock")):
        if root.is_dir():
            return images_dir, stores_dir

        with (
            pq.ParquetFile(parquet_path) as fold,
            TemporaryDirectory(dir=output_dir) as staging,
        ):
            info = json.loads(fold.schema_arrow.metadata[b"huggingface"])["info"]
            labels = info["features"]["categories"]["feature"]["names"]
            count = fold.metadata.num_rows
            if num_samples is not None and not 1 <= num_samples <= count:
                msg = f"num_samples must be between 1 and {count} for this fold."
                raise ValueError(msg)
            indices = (
                range(count)
                if num_samples is None
                else set(
                    np.random.default_rng(8).choice(count, num_samples, replace=False)
                )
            )

            stage = Path(staging) / root.name
            (stage / "images").mkdir(parents=True)
            (stage / "annotations").mkdir()
            columns = ["image", "instances", "categories"]
            batches = fold.iter_batches(batch_size=16, columns=columns)
            rows = chain.from_iterable(batch.to_pylist() for batch in batches)
            for index, row in enumerate(
                tqdm(rows, total=count, desc="Converting PanNuke")
            ):
                if index not in indices:
                    continue
                stem = f"{index:05d}"
                (stage / "images" / f"{stem}.png").write_bytes(row["image"]["bytes"])
                with closing(
                    SQLiteStore(stage / "annotations" / f"{stem}.db")
                ) as store:
                    store.append_many(
                        _nucleus_annotation(mask["bytes"], labels[category])
                        for mask, category in zip(
                            row["instances"], row["categories"], strict=True
                        )
                    )
            # Publish both folders together once the entire sample is converted.
            stage.rename(root)
    return images_dir, stores_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet_path", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--num-samples", type=int, help="Sample this many patches with seed 8."
    )
    args = parser.parse_args()
    convert_pannuke(args.parquet_path, args.output_dir, num_samples=args.num_samples)
