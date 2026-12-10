"""Test for utils."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn
from unittest.mock import patch

import cv2
import dask.array as da
import joblib
import numpy as np
import pandas as pd
import psutil
import pytest
import shapely
import tifffile
import torch
import zarr
from defusedxml import ElementTree as ET  # noqa: N817
from PIL import Image
from requests import HTTPError
from shapely.geometry import Polygon
from tifffile import TiffFile

from tests.test_annotation_stores import cell_polygon
from tiatoolbox import rcParam, utils
from tiatoolbox.annotation.storage import DictionaryStore, SQLiteStore
from tiatoolbox.enums import GeometryType
from tiatoolbox.models.architecture import fetch_pretrained_weights
from tiatoolbox.models.architecture.utils import (
    compile_model,
    is_torch_compile_compatible,
)
from tiatoolbox.utils import misc
from tiatoolbox.utils.exceptions import FileNotSupportedError
from tiatoolbox.utils.misc import (
    _semantic_segmentations_as_qupath_json,
    _tiles,
    cast_to_min_dtype,
    create_smart_array,
    dict_to_store_patch_predictions,
    get_zarr_array,
    imread,
    pad_contours,
    remove_padded_values_in_contours,
)
from tiatoolbox.utils.transforms import locsize2bounds

if TYPE_CHECKING:
    from tiatoolbox.type_hints import IntBounds

RNG = np.random.default_rng()  # Numpy Random Generator


def sub_pixel_read(
    test_image: np.ndarray,
    pillow_test_image: Image,
    bounds: IntBounds,
    ow: int,
    oh: int,
) -> None:
    """sub_pixel_read test helper function."""
    output = utils.image.sub_pixel_read(
        test_image,
        bounds,
        output_size=(ow, oh),
        pad_at_baseline=False,
    )
    assert (ow, oh) == tuple(output.shape[:2][::-1])

    output = utils.image.sub_pixel_read(
        pillow_test_image,
        bounds,
        output_size=(ow, oh),
        stride=[1, 1],
        pad_at_baseline=False,
    )
    assert (ow, oh) == tuple(output.shape[:2][::-1])


def test_imresize() -> None:
    """Test for imresize."""
    img = np.zeros((2000, 1000, 3))
    resized_img = utils.transforms.imresize(img, scale_factor=0.5)
    assert resized_img.shape == (1000, 500, 3)

    resized_img = utils.transforms.imresize(resized_img, scale_factor=2.0)
    assert resized_img.shape == (2000, 1000, 3)

    resized_img = utils.transforms.imresize(
        img,
        scale_factor=0.5,
        interpolation=cv2.INTER_CUBIC,
    )
    assert resized_img.shape == (1000, 500, 3)

    # test for dtype conversion, pairs of
    # (original type, converted type)
    test_dtypes = [
        (np.bool_, np.uint8),
        (np.int8, np.int16),
        (np.int16, np.int16),
        (np.int32, np.float32),
        (np.uint8, np.uint8),
        (np.uint16, np.uint16),
        (np.uint32, np.float32),
        (np.int64, np.float64),
        (np.uint64, np.float64),
        (np.float16, np.float32),
        (np.float32, np.float32),
        (np.float64, np.float64),
    ]
    img = np.zeros((100, 100, 3))
    for original_dtype, converted_dtype in test_dtypes:
        resized_img = utils.transforms.imresize(
            img.astype(original_dtype),
            scale_factor=0.5,
            interpolation=cv2.INTER_CUBIC,
        )
        assert resized_img.shape == (50, 50, 3)
        assert resized_img.dtype == converted_dtype

    # test resizing multiple channels
    img = RNG.integers(0, 256, (4, 4, 16))
    resized_img = utils.transforms.imresize(
        img,
        scale_factor=4,
        interpolation=cv2.INTER_CUBIC,
    )
    assert resized_img.shape == (16, 16, 16)

    # test for not supporting dtype
    img = RNG.integers(0, 256, (4, 4, 16))
    with pytest.raises((AttributeError, ValueError), match=r".*float128.*"):
        _ = utils.transforms.imresize(
            img.astype(np.float128),
            scale_factor=4,
            interpolation=cv2.INTER_CUBIC,
        )


def test_imresize_1x1() -> None:
    """Test imresize with 1x1 image."""
    img = np.zeros((1, 1, 3))
    resized_img = utils.transforms.imresize(img, scale_factor=10)
    assert resized_img.shape == (10, 10, 3)


def test_imresize_no_scale_factor() -> None:
    """Test for imresize with no scale_factor given."""
    img = np.zeros((2000, 1000, 3))
    resized_img = utils.transforms.imresize(img, output_size=(50, 100))
    assert resized_img.shape == (100, 50, 3)

    resized_img = utils.transforms.imresize(img, output_size=100)
    assert resized_img.shape == (100, 100, 3)


def test_imresize_output_size_interpolation() -> None:
    """Test imresize selects interpolation from output_size like scale_factor."""
    img = np.zeros((448, 448, 3), dtype=np.uint8)
    for output_size, scale_factor in [((224, 224), 0.5), ((896, 896), 2.0)]:
        interpolations = []
        for kwargs in ({"output_size": output_size}, {"scale_factor": scale_factor}):
            with patch.object(cv2, "resize", wraps=cv2.resize) as mock_resize:
                utils.transforms.imresize(img, **kwargs)
            interpolations.append(mock_resize.call_args.kwargs["interpolation"])
        assert interpolations[0] == interpolations[1]


def test_imresize_no_scale_factor_or_output_size() -> None:
    """Test imresize with no scale_factor or output_size."""
    img = np.zeros((2000, 1000, 3))
    with pytest.raises(TypeError, match="One of scale_factor and output_size"):
        utils.transforms.imresize(img)


def test_background_composite() -> None:
    """Test for background composite."""
    new_im = np.zeros((2000, 2000, 4)).astype("uint8")
    new_im[:1000, :, 3] = 255
    im = utils.transforms.background_composite(new_im, alpha=False)
    assert np.all(im[1000:, :, :] == 255)
    assert np.all(im[:1000, :, :] == 0)

    im = utils.transforms.background_composite(new_im, alpha=True)
    assert np.all(im[:, :, 3] == 255)

    new_im = Image.fromarray(new_im)
    im = utils.transforms.background_composite(new_im, alpha=True)
    assert np.all(im[:, :, 3] == 255)


def test_mpp2common_objective_power() -> None:
    """Test approximate conversion of mpp to objective power."""
    mapping = [
        (0.05, 100),
        (0.07, 100),
        (0.10, 100),
        (0.12, 90),
        (0.15, 60),
        (0.29, 40),
        (0.30, 40),
        (0.49, 20),
        (0.60, 20),
        (1.00, 10),
        (1.20, 10),
        (2.00, 5),
        (2.40, 4),
        (3.00, 4),
        (4.0, 2.5),
        (4.80, 2),
        (8.00, 1.25),
        (9.00, 1),
    ]
    for mpp, result in mapping:
        assert utils.misc.mpp2common_objective_power(mpp) == result
        assert np.array_equal(
            utils.misc.mpp2common_objective_power([mpp] * 2),
            [result] * 2,
        )


def test_ppu2mpp_invalid_units() -> None:
    """Test ppu2mpp with invalid units."""
    with pytest.raises(ValueError, match="Invalid units"):
        utils.misc.ppu2mpp(1, units="invalid")


def test_ppu2mpp() -> None:
    """Test converting pixels-per-unit to mpp with ppu2mpp."""
    assert utils.misc.ppu2mpp(1, units="in") == 25_400
    assert utils.misc.ppu2mpp(1, units="inch") == 25_400
    assert utils.misc.ppu2mpp(1, units="mm") == 1_000
    assert utils.misc.ppu2mpp(1, units="cm") == 10_000
    assert utils.misc.ppu2mpp(1, units=2) == 25_400  # inch
    assert utils.misc.ppu2mpp(1, units=3) == 10_000  # cm
    assert utils.misc.ppu2mpp(72, units="in") == pytest.approx(352.8, abs=0.1)
    assert utils.misc.ppu2mpp(50_000, units="in") == pytest.approx(0.508, abs=0.1)


def test_assert_dtype_int() -> None:
    """Test AssertionError for dtype test."""
    utils.misc.assert_dtype_int(input_var=np.array([1, 2]))
    with pytest.raises(AssertionError):
        utils.misc.assert_dtype_int(
            input_var=np.array([1.0, 2]),
            message="Bounds must be integers.",
        )


def test_safe_padded_read_non_int_bounds() -> None:
    """Test safe_padded_read with non-integer bounds."""
    data = np.zeros((16, 16))

    bounds = (1.5, 1, 5, 5)
    with pytest.raises(TypeError, match="integer"):
        utils.image.safe_padded_read(data, bounds)


def test_safe_padded_read_negative_padding() -> None:
    """Test safe_padded_read with negative bounds."""
    data = np.zeros((16, 16))

    bounds = (1, 1, 5, 5)
    with pytest.raises(ValueError, match="negative"):
        utils.image.safe_padded_read(data, bounds, padding=-1)


def test_safe_padded_read_pad_mode_none() -> None:
    """Test safe_padded_read with pad_mode=None."""
    data = np.zeros((16, 16))
    bounds = (-5, -5, 5, 5)
    region = utils.image.safe_padded_read(data, bounds, pad_mode=None)
    assert region.shape == (5, 5)


def test_safe_padded_read_padding_formats() -> None:
    """Test safe_padded_read with different padding argument formats."""
    data = np.zeros((16, 16))
    bounds = (0, 0, 8, 8)
    stride = (1, 1)
    for padding in [1, [1], (1,), [1, 1], (1, 1), [1] * 4]:
        region = utils.image.safe_padded_read(
            data,
            bounds,
            padding=padding,
            stride=stride,
        )
        assert region.shape == (8 + 2, 8 + 2)


def test_safe_padded_read_pad_kwargs(source_image: Path) -> None:
    """Test passing extra kwargs to safe_padded_read for np.pad."""
    data = utils.imread(str(source_image))
    bounds = (0, 0, 8, 8)
    padding = 2
    region = utils.image.safe_padded_read(
        data,
        bounds,
        pad_mode="reflect",
        padding=padding,
    )
    even_region = utils.image.safe_padded_read(
        data,
        bounds,
        pad_mode="reflect",
        padding=padding,
        pad_kwargs={
            "reflect_type": "even",
        },
    )
    assert np.all(region == even_region)

    odd_region = utils.image.safe_padded_read(
        data,
        bounds,
        pad_mode="reflect",
        padding=padding,
        pad_kwargs={
            "reflect_type": "odd",
        },
    )
    assert not np.all(region == odd_region)


def test_safe_padded_read_pad_constant_values() -> None:
    """Test safe_padded_read with custom pad constant values.

    This test creates an image of zeros and reads the whole image with a
    padding of 1 and constant values of 10 for padding. It then checks
    for a 1px border of 10s all the way around the zeros.
    """
    for side_len in range(1, 5):
        data = np.zeros((side_len, side_len))
        bounds = (0, 0, side_len, side_len)
        padding = 1
        region = utils.image.safe_padded_read(
            data,
            bounds,
            padding=padding,
            pad_constant_values=10,
        )

        assert np.sum(region == 10) == (4 * side_len) + 4


def test_process_contours_with_offset() -> None:
    """Test contour coordinates are shifted when offset is provided."""
    contours = [
        np.array(
            [[[10, 20]]],
            dtype=np.int32,
        ),
    ]

    hierarchy = np.array(
        [[[-1, -1, -1, -1]]],
        dtype=np.int32,
    )

    annotations = utils.misc.process_contours(
        contours=contours,
        hierarchy=hierarchy,
        scale_factor=(1.0, 1.0),
        offset=np.array([5, 7]),
    )

    assert len(annotations) == 1

    point = annotations[0].geometry

    assert point.x == 15
    assert point.y == 27


def test_fuzz_safe_padded_read_edge_padding() -> None:
    """Fuzz test for padding at edges of an image.

    This test creates a 16x16 image with a gradient from 1 to 17 across
    it. A region is read using safe_padded_read with a constant padding
    of 0 and an offset by some random 'shift' amount between 1 and 16.
    The resulting image is checked for the correct number of 0 values.

    """
    rng = np.random.default_rng(0)
    for _ in range(1000):
        data = np.repeat([range(1, 17)], 16, axis=0)

        # Create bounds to fit the image and shift off by one
        # randomly in x or y
        sign = (-1) ** RNG.integers(0, 1)
        axis = rng.integers(0, 1)
        shift = np.tile([1 - axis, axis], 2)
        shift_magnitude = rng.integers(1, 16)
        bounds = np.array([0, 0, 16, 16]) + (shift * sign * shift_magnitude)

        region = utils.image.safe_padded_read(data, bounds)

        assert np.sum(region == 0) == (16 * shift_magnitude)


def test_fuzz_safe_padded_read() -> None:
    """Fuzz test for safe_padded_read."""
    rng = np.random.default_rng(0)
    for _ in range(1000):
        data = rng.integers(0, 255, (16, 16))

        loc = rng.integers(0, 16, 2)
        size = (16, 16)
        bounds = locsize2bounds(loc, size)
        padding = RNG.integers(0, 16)
        region = utils.image.safe_padded_read(data, bounds, padding=padding)
        assert all(np.array(region.shape) == 16 + 2 * padding)


def test_safe_padded_read_padding_shape() -> None:
    """Test safe_padded_read for invalid padding shape."""
    data = np.zeros((16, 16))

    bounds = (1, 1, 5, 5)
    with pytest.raises(ValueError, match="size 3"):
        utils.image.safe_padded_read(data, bounds, padding=(1, 1, 1))


def test_safe_padded_read_stride_shape() -> None:
    """Test safe_padded_read for invalid stride size."""
    data = np.zeros((16, 16))

    bounds = (1, 1, 5, 5)
    with pytest.raises(ValueError, match="size 1 or 2"):
        utils.image.safe_padded_read(data, bounds, stride=(1, 1, 1))


def test_sub_pixel_read(source_image: Path) -> None:
    """Test sub-pixel numpy image reads with known tricky parameters."""
    image_path = Path(source_image)
    assert image_path.exists()
    test_image = utils.imread(image_path)
    pillow_test_image = Image.fromarray(test_image)

    x = 6
    y = -4
    w = 21.805648705868652
    h = 0.9280264518437986
    bounds = (x, y, x + w, y + h)
    ow = 88
    oh = 98

    sub_pixel_read(test_image, pillow_test_image, bounds, ow, oh)

    x = 13
    y = 15
    w = 29.46
    h = 6.92
    bounds = (x, y, x + w, y + h)
    ow = 93
    oh = 34

    sub_pixel_read(test_image, pillow_test_image, bounds, ow, oh)


def test_aligned_padded_sub_pixel_read(source_image: Path) -> None:
    """Test sub-pixel numpy image reads with pixel-aligned bounds."""
    image_path = Path(source_image)
    assert image_path.exists()
    test_image = utils.imread(image_path)

    x = 1
    y = 1
    w = 5
    h = 5
    padding = 1
    bounds = (x, y, x + w, y + h)
    ow = 4
    oh = 4
    output = utils.image.sub_pixel_read(
        test_image,
        bounds,
        output_size=(ow, oh),
        padding=padding,
        pad_at_baseline=False,
    )
    assert (ow + 2 * padding, oh + 2 * padding) == tuple(output.shape[:2][::-1])


def test_sub_pixel_read_with_pad_kwargs(source_image: Path) -> None:
    """Test sub-pixel numpy image reads with pad kwargs."""
    image_path = Path(source_image)
    assert image_path.exists()
    test_image = utils.imread(image_path)

    x = 1
    y = 1
    w = 5
    h = 5
    padding = 1
    bounds = (x, y, x + w, y + h)
    ow = 4
    oh = 4
    output = utils.image.sub_pixel_read(
        test_image,
        bounds,
        (ow, oh),
        padding=padding,
        pad_mode="reflect",
        pad_kwargs={"reflect_type": "even"},
        pad_at_baseline=False,
    )
    assert (ow + 2 * padding, oh + 2 * padding) == tuple(output.shape[:2][::-1])


def test_non_aligned_padded_sub_pixel_read(source_image: Path) -> None:
    """Test sub-pixel numpy image reads with non-pixel-aligned bounds."""
    image_path = Path(source_image)
    assert image_path.exists()
    test_image = utils.imread(image_path)

    x = 0.5
    y = 0.5
    w = 4
    h = 4
    for padding in [1, 2, 3]:
        bounds = (x, y, x + w, y + h)
        ow = 4
        oh = 4
        output = utils.image.sub_pixel_read(
            test_image,
            bounds,
            (ow, oh),
            padding=padding,
            pad_at_baseline=False,
        )

        assert (ow + 2 * padding, oh + 2 * padding) == tuple(output.shape[:2][::-1])


def test_non_baseline_padded_sub_pixel_read(source_image: Path) -> None:
    """Test sub-pixel numpy image reads with baseline padding."""
    image_path = Path(source_image)
    assert image_path.exists()
    test_image = utils.imread(image_path)

    x = 0.5
    y = 0.5
    w = 4
    h = 4
    for padding in [1, 2, 3]:
        bounds = (x, y, x + w, y + h)
        ow = 8
        oh = 8
        output = utils.image.sub_pixel_read(
            test_image,
            bounds,
            (ow, oh),
            padding=padding,
            pad_at_baseline=True,
        )
        assert (ow + 2 * 2 * padding, oh + 2 * 2 * padding) == tuple(
            output.shape[:2][::-1],
        )


def test_sub_pixel_read_pad_mode_none() -> None:
    """Test sub_pixel_read with invalid interpolation."""
    data = np.ones((16, 16))

    bounds = (-1, -1, 5, 5)
    region = utils.image.sub_pixel_read(
        data,
        bounds,
        (6, 6),
        pad_mode="none",
        pad_at_baseline=False,
    )
    assert region.shape[:2] == (5, 5)


def test_sub_pixel_read_invalid_interpolation() -> None:
    """Test sub_pixel_read with invalid interpolation."""
    data = np.zeros((16, 16))
    out_size = data.shape

    bounds = (1.5, 1, 5, 5)
    with pytest.raises(ValueError, match="interpolation"):
        utils.image.sub_pixel_read(
            data,
            bounds,
            out_size,
            interpolation="fizz",
            pad_at_baseline=False,
        )


def test_sub_pixel_read_invalid_bounds() -> None:
    """Test sub_pixel_read with invalid bounds."""
    data = np.zeros((16, 16))
    out_size = data.shape

    bounds = (0, 0, 0, 0)
    with pytest.raises(ValueError, match="Bounds must have non-zero size"):
        utils.image.sub_pixel_read(data, bounds, out_size, pad_at_baseline=False)

    bounds = (1.5, 1, 1.5, 0)
    with pytest.raises(ValueError, match="Bounds must have non-zero size"):
        utils.image.sub_pixel_read(data, bounds, out_size, pad_at_baseline=False)


def test_sub_pixel_read_pad_at_baseline() -> None:
    """Test sub_pixel_read with baseline padding."""
    data = np.zeros((16, 16))
    out_size = data.shape
    bounds = (0, 0, 8, 8)
    for padding in range(3):
        region = utils.image.sub_pixel_read(
            data,
            bounds,
            output_size=out_size,
            padding=padding,
            pad_at_baseline=True,
        )
        assert region.shape == (16 + 4 * padding, 16 + 4 * padding)

    region = utils.image.sub_pixel_read(
        data,
        bounds,
        out_size,
        pad_at_baseline=True,
        read_func=utils.image.safe_padded_read,
    )
    assert region.shape == (16, 16)


def test_sub_pixel_read_bad_read_func() -> None:
    """Test sub_pixel_read with read_func returning None."""
    data = np.zeros((16, 16))
    out_size = data.shape
    bounds = (0, 0, 8, 8)

    def bad_read_func(
        img: np.ndarray,  # noqa: ARG001
        bounds: IntBounds,  # noqa: ARG001
        *kwargs: dict,  # noqa: ARG001
    ) -> None:
        """Dummy function for a failing test."""
        return

    with pytest.raises(ValueError, match="None"):
        utils.image.sub_pixel_read(
            data,
            bounds,
            out_size,
            read_func=bad_read_func,
            pad_at_baseline=False,
        )


def test_sub_pixel_read_padding_formats() -> None:
    """Test sub_pixel_read with different padding argument formats."""
    data = np.zeros((16, 16))
    out_size = data.shape
    bounds = (0, 0, 8, 8)
    for padding in [1, [1], (1,), [1, 1], (1, 1), [1] * 4]:
        region = utils.image.sub_pixel_read(
            data,
            bounds,
            out_size,
            padding=padding,
            pad_at_baseline=True,
        )
        assert region.shape == (16 + 4, 16 + 4)
        region = utils.image.sub_pixel_read(
            data,
            bounds,
            out_size,
            padding=padding,
            pad_at_baseline=False,
        )
        assert region.shape == (16 + 2, 16 + 2)


def test_sub_pixel_read_negative_size_bounds(source_image: Path) -> None:
    """Test sub_pixel_read with different padding argument formats."""
    image_path = Path(source_image)
    assert image_path.exists()
    test_image = utils.imread(image_path)

    ow = 25
    oh = 25

    x = 5
    y = 5
    w = -4.5
    h = -4.5
    bounds = locsize2bounds((x, y), (w, h))
    output = utils.image.sub_pixel_read(
        test_image,
        bounds,
        (ow, oh),
        pad_at_baseline=False,
    )

    x = 0.5
    y = 0.5
    w = 4.5
    h = 4.5
    bounds = locsize2bounds((x, y), (w, h))
    print(bounds)
    flipped_output = utils.image.sub_pixel_read(
        test_image,
        bounds,
        (ow, oh),
        pad_at_baseline=False,
    )

    assert np.all(np.fliplr(np.flipud(flipped_output)) == output)


def test_fuzz_sub_pixel_read(source_image: Path) -> None:
    """Fuzz test for numpy sub-pixel image reads."""
    rng = np.random.default_rng(0)

    image_path = Path(source_image)
    assert image_path.exists()
    test_image = utils.imread(image_path)

    test_size = 10000
    all_x = rng.integers(-5, 32 - 5, size=test_size)
    all_y = rng.integers(-5, 32 - 5, size=test_size)
    all_w = rng.random(size=test_size) * rng.integers(1, 32, size=test_size)
    all_h = rng.random(size=test_size) * rng.integers(1, 32, size=test_size)
    all_ow = rng.integers(4, 128, size=test_size)
    all_oh = rng.integers(4, 128, size=test_size)

    for i in range(test_size):
        x = all_x[i]
        y = all_y[i]
        w = all_w[i]
        h = all_h[i]
        bounds = (x, y, x + w, y + h)
        ow = all_ow[i]
        oh = all_oh[i]
        output = utils.image.sub_pixel_read(
            test_image,
            bounds,
            output_size=(ow, oh),
            interpolation="linear",
            pad_at_baseline=False,
        )
        assert (ow, oh) == tuple(output.shape[:2][::-1])


def test_fuzz_padded_sub_pixel_read(source_image: Path) -> None:
    """Fuzz test for numpy sub-pixel image reads with padding."""
    rng = np.random.default_rng(0)

    image_path = Path(source_image)
    assert image_path.exists()
    test_image = utils.imread(image_path)

    for _ in range(10000):
        x = rng.integers(-5, 32 - 5)
        y = rng.integers(-5, 32 - 5)
        w = 4 + rng.random() * rng.integers(1, 32)
        h = 4 + rng.random() * rng.integers(1, 32)
        padding = rng.integers(0, 2)
        bounds = (x, y, x + w, y + h)
        ow = rng.integers(4, 128)
        oh = rng.integers(4, 128)
        output = utils.image.sub_pixel_read(
            test_image,
            bounds,
            (ow, oh),
            interpolation="linear",
            padding=padding,
            pad_kwargs={"constant_values": 0},
            pad_at_baseline=False,
        )
        assert (ow + 2 * padding, oh + 2 * padding) == tuple(output.shape[:2][::-1])


def test_sub_pixel_read_interpolation_modes() -> None:
    """Test sub_pixel_read with different padding argument formats."""
    data = np.mgrid[:16:1, :16:1].sum(0).astype(np.uint8)
    out_size = data.shape
    bounds = (0, 0, 8, 8)
    for mode in ["nearest", "linear", "cubic", "lanczos"]:
        output = utils.image.sub_pixel_read(
            data,
            bounds,
            out_size,
            interpolation=mode,
            pad_at_baseline=False,
        )
        assert output.shape == out_size


def test_sub_pixel_read_incorrect_read_func_return() -> None:
    """Test for sub pixel reading with incorrect read func return."""
    bounds = (0, 0, 8, 8)
    image = np.ones((10, 10))

    def read_func(*args: tuple, **kwargs: dict) -> np.ndarray:  # noqa: ARG001
        """Dummy read function for tests."""
        return np.ones((5, 5))

    with pytest.raises(ValueError, match="incorrect size"):
        utils.image.sub_pixel_read(
            image,
            bounds=bounds,
            output_size=(10, 10),
            read_func=read_func,
            pad_at_baseline=False,
        )


def test_sub_pixel_read_empty_read_func_return() -> None:
    """Test for sub pixel reading with empty read func return."""
    bounds = (0, 0, 8, 8)
    image = np.ones((10, 10))

    def read_func(*args: tuple, **kwargs: dict) -> np.ndarray:  # noqa: ARG001
        """Dummy read function for tests."""
        return np.ones((0, 0))

    with pytest.raises(ValueError, match="is empty"):
        utils.image.sub_pixel_read(
            image,
            bounds=bounds,
            output_size=(10, 10),
            read_func=read_func,
            pad_at_baseline=False,
        )


def test_sub_pixel_read_empty_bounds() -> None:
    """Test for sub pixel reading with empty bounds."""
    bounds = (0, 0, 2, 2)
    image = np.ones((10, 10))

    with pytest.raises(ValueError, match=r"Bounds have zero size after padding."):
        utils.image.sub_pixel_read(
            image,
            bounds=bounds,
            output_size=(2, 2),
            padding=-1,
            pad_at_baseline=False,
        )


def test_fuzz_bounds2locsize() -> None:
    """Fuzz test for bounds2size."""
    rng = np.random.default_rng(0)
    for _ in range(1000):
        size = (rng.integers(-1000, 1000), rng.integers(-1000, 1000))
        location = (rng.integers(-1000, 1000), rng.integers(-1000, 1000))
        bounds = (*location, *(sum(x) for x in zip(size, location, strict=False)))
        assert utils.transforms.bounds2locsize(bounds)[1] == pytest.approx(size)


def test_fuzz_bounds2locsize_lower() -> None:
    """Fuzz test for bounds2size with origin lower."""
    rng = np.random.default_rng(0)
    for _ in range(1000):
        loc = (rng.random(2) - 0.5) * 1000
        size = (rng.random(2) - 0.5) * 1000

        fuzz_bounds = [0, *size[::-1], 0]  # L T R B

        bounds = np.tile(loc, 2) + fuzz_bounds  # L T R B

        _, s = utils.transforms.bounds2locsize(bounds, origin="lower")

        assert s == pytest.approx(size)


def test_fuzz_roundtrip_bounds2size() -> None:
    """Fuzz roundtrip bounds2locsize and locsize2bounds."""
    rng = np.random.default_rng(0)
    for _ in range(1000):
        loc = (rng.random(2) - 0.5) * 1000
        size = (rng.random(2) - 0.5) * 1000
        assert utils.transforms.bounds2locsize(
            utils.transforms.locsize2bounds(loc, size),
        )


def test_bounds2size_value_error() -> None:
    """Test bounds to size ValueError."""
    with pytest.raises(ValueError, match="Invalid origin"):
        utils.transforms.bounds2locsize((0, 0, 1, 1), origin="middle")


def test_bounds2slices_invalid_stride() -> None:
    """Test bounds2slices raises ValueError with invalid stride."""
    bounds = (0, 0, 10, 10)
    with pytest.raises(ValueError, match="Invalid stride"):
        utils.transforms.bounds2slices(bounds, stride=(1, 1, 1))


def test_pad_bounds_sample_cases() -> None:
    """Test sample inputs for pad_bounds."""
    output = utils.transforms.pad_bounds([0] * 4, 1)
    assert np.array_equal(output, (-1, -1, 1, 1))

    output = utils.transforms.pad_bounds((0, 0, 10, 10), (1, 2))
    assert np.array_equal(output, (-1, -2, 11, 12))


def test_pad_bounds_invalid_inputs() -> None:
    """Test invalid inputs for pad_bounds."""
    with pytest.raises(ValueError, match="even"):
        utils.transforms.pad_bounds(bounds=(0, 0, 10), padding=1)

    with pytest.raises(ValueError, match="Invalid number of padding"):
        utils.transforms.pad_bounds(bounds=(0, 0, 10, 10), padding=(1, 1, 1))

    # Normal case for control
    utils.transforms.pad_bounds(bounds=(0, 0, 10, 10), padding=1)


def test_contrast_enhancer() -> None:
    """Test contrast enhancement functionality."""
    # input array to the contrast_enhancer function
    input_array = np.array(
        [
            [[37, 244, 193], [106, 235, 128], [71, 140, 47]],
            [[103, 184, 72], [20, 188, 238], [126, 7, 0]],
            [[137, 195, 204], [32, 203, 170], [101, 77, 133]],
        ],
        dtype=np.uint8,
    )

    # expected output of the contrast_enhancer
    result_array = np.array(
        [
            [[35, 255, 203], [110, 248, 133], [72, 146, 46]],
            [[106, 193, 73], [17, 198, 251], [131, 3, 0]],
            [[143, 205, 215], [30, 214, 178], [104, 78, 139]],
        ],
        dtype=np.uint8,
    )

    with pytest.raises(AssertionError):
        # Contrast_enhancer requires image input to be of dtype uint8
        utils.misc.contrast_enhancer(np.float32(input_array), low_p=2, high_p=98)

    # Calculating the contrast enhanced version of input_array
    output_array = utils.misc.contrast_enhancer(input_array, low_p=2, high_p=98)
    # The out_put array should be equal to expected result_array
    assert np.all(result_array == output_array)
    # Calculating the contrast enhanced version of input_array
    input_array = np.array([0, 255], dtype=np.uint8)
    result_array = np.array([0, 255], dtype=np.uint8)
    output_array = utils.misc.contrast_enhancer(input_array, low_p=98, high_p=2)
    # The out_put array should be equal to expected result_array
    assert np.all(result_array == output_array)
    input_array = np.array([0, 0], dtype=np.uint8)
    result_array = np.array([0, 0], dtype=np.uint8)
    output_array = utils.misc.contrast_enhancer(input_array, low_p=98, high_p=2)
    # The out_put array should be equal to expected result_array
    assert np.all(result_array == output_array)

    input_array = np.array(
        [
            [37, 244, 193, 106, 235, 128, 71, 140, 47],
            [103, 184, 72, 20, 188, 238, 126, 7, 0],
            [137, 195, 204, 32, 203, 170, 101, 77, 133],
        ],
        dtype=np.uint8,
    )

    # expected output of the contrast_enhancer
    result_array = np.array(
        [
            [35, 255, 203, 110, 248, 133, 72, 146, 46],
            [106, 193, 73, 17, 198, 251, 131, 3, 0],
            [143, 205, 215, 30, 214, 178, 104, 78, 139],
        ],
        dtype=np.uint8,
    )

    # Calculating the contrast enhanced version of input_array
    output_array = utils.misc.contrast_enhancer(input_array, low_p=2, high_p=98)
    # The out_put array should be equal to expected result_array
    assert np.all(result_array == output_array)


def test_load_stain_matrix(track_tmp_path: Path) -> None:
    """Test to load stain matrix."""
    with pytest.raises(FileNotSupportedError):
        utils.misc.load_stain_matrix("/samplefile.xlsx")

    with pytest.raises(TypeError):
        # load_stain_matrix requires numpy array as input providing list here
        utils.misc.load_stain_matrix([1, 2, 3])

    stain_matrix = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])
    pd.DataFrame(stain_matrix).to_csv(
        Path(track_tmp_path).joinpath("sm.csv"), index=False
    )
    out_stain_matrix = utils.misc.load_stain_matrix(
        Path(track_tmp_path).joinpath("sm.csv")
    )
    assert np.all(out_stain_matrix == stain_matrix)

    np.save(str(Path(track_tmp_path).joinpath("sm.npy")), stain_matrix)
    out_stain_matrix = utils.misc.load_stain_matrix(
        Path(track_tmp_path).joinpath("sm.npy")
    )
    assert np.all(out_stain_matrix == stain_matrix)


def test_get_luminosity_tissue_mask() -> None:
    """Test get luminosity tissue mask."""
    with pytest.raises(ValueError, match="Empty tissue mask"):
        utils.misc.get_luminosity_tissue_mask(img=np.zeros((100, 100, 3)), threshold=0)


def test_read_point_annotations(  # noqa: PLR0915
    track_tmp_path: Path,
    patch_extr_csv: Path,
    patch_extr_csv_noheader: Path,
    patch_extr_svs_csv: Path,
    patch_extr_svs_header: Path,
    patch_extr_npy: Path,
    patch_extr_json: Path,
    patch_extr_2col_json: Path,
) -> None:
    """Test read point annotations reads csv, ndarray, npy and json correctly."""
    labels = Path(patch_extr_csv)

    labels_table = pd.read_csv(labels)

    # Test csv read with header
    out_table = utils.misc.read_locations(labels)
    assert all(labels_table == out_table)
    assert out_table.shape[1] == 3

    # Test csv read without header
    labels = Path(patch_extr_csv_noheader)
    out_table = utils.misc.read_locations(labels)
    assert all(labels_table == out_table)
    assert out_table.shape[1] == 3

    labels = Path(patch_extr_svs_csv)
    out_table = utils.misc.read_locations(labels)
    assert out_table.shape[1] == 3

    labels = Path(patch_extr_svs_header)
    out_table = utils.misc.read_locations(labels)
    assert out_table.shape[1] == 3

    # Test npy read
    labels = Path(patch_extr_npy)
    out_table = utils.misc.read_locations(labels)
    assert all(labels_table == out_table)
    assert out_table.shape[1] == 3

    # Test pd dataframe read
    out_table = utils.misc.read_locations(labels_table)
    assert all(labels_table == out_table)
    assert out_table.shape[1] == 3

    labels_table_2 = labels_table.drop("class", axis=1)
    out_table = utils.misc.read_locations(labels_table_2)
    assert all(labels_table == out_table)
    assert out_table.shape[1] == 3

    # Test json read
    labels = Path(patch_extr_json)
    out_table = utils.misc.read_locations(labels)
    assert all(labels_table == out_table)
    assert out_table.shape[1] == 3

    # Test json read 2 columns
    labels = Path(patch_extr_2col_json)
    out_table = utils.misc.read_locations(labels)
    assert all(labels_table == out_table)
    assert out_table.shape[1] == 3

    # Test numpy array
    out_table = utils.misc.read_locations(labels_table.to_numpy())
    assert all(labels_table == out_table)
    assert out_table.shape[1] == 3

    out_table = utils.misc.read_locations(labels_table.to_numpy()[:, 0:2])
    assert all(labels_table == out_table)
    assert out_table.shape[1] == 3

    # Test if input array does not have 2 or 3 columns
    with pytest.raises(ValueError, match="Numpy table should be of format"):
        _ = utils.misc.read_locations(labels_table.to_numpy()[:, 0:1])

    # Test if input npy does not have 2 or 3 columns
    labels = track_tmp_path.joinpath("test_gt_3col.npy")
    with Path.open(labels, "wb") as f:
        np.save(f, np.zeros((3, 4)))

    with pytest.raises(ValueError, match="Numpy table should be of format"):
        _ = utils.misc.read_locations(labels)

    # Test if input pd DataFrame does not have 2 or 3 columns
    with pytest.raises(ValueError, match="Input table must have 2 or 3 columns"):
        _ = utils.misc.read_locations(labels_table.drop(["y", "class"], axis=1))

    labels = Path("./samplepatch_extraction.test")
    with pytest.raises(FileNotSupportedError):
        _ = utils.misc.read_locations(labels)

    with pytest.raises(TypeError):
        _ = utils.misc.read_locations(["a", "b", "c"])


def test_grab_files_from_dir(sample_visual_fields: Path) -> None:
    """Test grab files from dir utils.misc."""
    file_parent_dir = Path(__file__).parent
    input_path = file_parent_dir.joinpath("data")

    file_types = "*.tif, *.png, *.jpg"

    out = utils.misc.grab_files_from_dir(
        input_path=sample_visual_fields,
        file_types=file_types,
    )
    assert len(out) == 5

    out = utils.misc.grab_files_from_dir(
        input_path=input_path.parent,
        file_types="test_utils*",
    )

    assert len(out) == 1
    assert str(Path(__file__)) == str(out[0])

    out = utils.misc.grab_files_from_dir(input_path=input_path, file_types="*.py")
    assert len(out) == 0


def test_download_unzip_data(track_tmp_path: Path) -> None:
    """Test download and unzip data from utils.misc."""
    url = "https://huggingface.co/datasets/TIACentre/TIAToolBox_Remote_Samples/resolve/main/testdata/utils/test_directory.zip"
    save_dir_path = track_tmp_path / "tmp"
    save_dir_path.mkdir()
    save_zip_path1 = misc.download_data(url, save_dir=save_dir_path)
    save_zip_path2 = misc.download_data(
        url,
        save_dir=save_dir_path,
        overwrite=True,
    )  # do overwrite
    assert save_zip_path1 == save_zip_path2

    misc.unzip_data(save_zip_path1, save_dir_path, del_zip=False)  # not remove
    assert save_zip_path1.exists()
    misc.unzip_data(save_zip_path1, save_dir_path)

    extracted_path = save_dir_path / "test_directory"
    # to avoid hidden files in case of MAC-OS or Windows (?)
    extracted_dirs = [
        f.name
        for f in extracted_path.iterdir()
        if f.is_dir() and not f.name.startswith(".")
    ]
    extracted_dirs.sort()  # ensure same ordering
    assert extracted_dirs == ["dir1", "dir2", "dir3"]

    shutil.rmtree(save_dir_path, ignore_errors=True)


def test_download_data(track_tmp_path: Path) -> None:
    """Test download data from utils.misc."""
    url = "https://huggingface.co/datasets/TIACentre/TIAToolBox_Remote_Samples/resolve/main/testdata/utils/test_directory.zip"

    save_dir_path = track_tmp_path / "downloads"
    save_zip_path = save_dir_path / "test_directory.zip"

    misc.download_data(url, save_zip_path, overwrite=True)  # overwrite
    with Path.open(save_zip_path, "rb") as handle:
        old_hash = hashlib.sha256(handle.read()).hexdigest()
    # modify the content
    with Path.open(save_zip_path, "wb") as fptr:
        fptr.write(b"dataXXX")  # random data
    with Path.open(save_zip_path, "rb") as handle:
        bad_hash = hashlib.sha256(handle.read()).hexdigest()
    assert old_hash != bad_hash
    misc.download_data(url, save_zip_path, overwrite=True)  # overwrite
    with Path.open(save_zip_path, "rb") as handle:
        new_hash = hashlib.sha256(handle.read()).hexdigest()
    assert new_hash == old_hash

    # Test not overwriting
    # Modify the content
    with Path.open(save_zip_path, "wb") as handle:
        handle.write(b"dataXXX")  # random data
    with Path.open(save_zip_path, "rb") as handle:
        bad_hash = hashlib.sha256(handle.read()).hexdigest()
    assert old_hash != bad_hash
    misc.download_data(url, save_zip_path, overwrite=False)  # data already exists
    with Path.open(save_zip_path, "rb") as handle:
        new_hash = hashlib.sha256(handle.read()).hexdigest()
    assert new_hash == bad_hash

    shutil.rmtree(save_dir_path, ignore_errors=True)  # remove data
    misc.download_data(url, save_zip_path)  # to test skip download
    assert Path.exists(save_zip_path)

    # Test that file exists and no unzip - should return early
    result_path = misc.download_data(url, save_zip_path, overwrite=False, unzip=False)
    assert result_path == save_zip_path
    assert save_zip_path.exists()

    # Test download with unzip=True
    unzip_save_path = save_dir_path / "test_unzip.zip"
    unzipped_path = misc.download_data(url, unzip_save_path, overwrite=True, unzip=True)
    assert unzipped_path.exists()
    assert unzipped_path.is_dir()
    assert unzipped_path.name == "test_unzip"  # stem of the zip file

    shutil.rmtree(save_dir_path, ignore_errors=True)

    # URL not valid
    # shouldn't use save_path if test runs correctly
    save_path = save_dir_path / "temp"
    with pytest.raises(HTTPError):
        misc.download_data(
            "https://huggingface.co/datasets/TIACentre/TIAToolBox_Remote_Samples/resolve/main/invalid_url",
            save_path,
        )

    # Both save_dir and save_path are specified
    with pytest.raises(ValueError, match="save_path and save_dir"):
        misc.download_data(url, save_dir=save_dir_path, save_path=save_path)

    # None of save_dir and save_path are specified
    with pytest.raises(ValueError, match="save_path or save_dir"):
        misc.download_data(url)


def test_parse_cv2_interpolaton() -> None:
    """Test parsing interpolation modes for cv2."""
    cases = [str.upper, str.lower, str.capitalize]
    mode_strings = ["cubic", "linear", "area", "lanczos"]
    mode_enums = [cv2.INTER_CUBIC, cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_LANCZOS4]
    for string, cv2_enum in zip(mode_strings, mode_enums, strict=False):
        for case in cases:
            assert utils.misc.parse_cv2_interpolaton(case(string)) == cv2_enum
            assert utils.misc.parse_cv2_interpolaton(cv2_enum) == cv2_enum

    with pytest.raises(ValueError, match="interpolation"):
        assert utils.misc.parse_cv2_interpolaton(1337)


def test_make_bounds_size_positive() -> None:
    """Test make_bounds_size_positive outputs positive bounds."""
    # Horizontal only
    bounds = (0, 0, -10, 10)
    pos_bounds, fliplr, flipud = utils.image.make_bounds_size_positive(bounds)
    _, size = utils.transforms.bounds2locsize(pos_bounds)
    assert len(size) == 2
    assert size[0] > 0
    assert size[1] > 0
    assert fliplr is True
    assert flipud is False

    # Vertical only
    bounds = (0, 0, 10, -10)
    pos_bounds, fliplr, flipud = utils.image.make_bounds_size_positive(bounds)
    _, size = utils.transforms.bounds2locsize(pos_bounds)
    assert len(size) == 2
    assert size[0] > 0
    assert size[1] > 0
    assert fliplr is False
    assert flipud is True

    # Both
    bounds = (0, 0, -10, -10)
    pos_bounds, fliplr, flipud = utils.image.make_bounds_size_positive(bounds)
    _, size = utils.transforms.bounds2locsize(pos_bounds)
    assert len(size) == 2
    assert size[0] > 0
    assert size[1] > 0
    assert fliplr is True
    assert flipud is True


def test_crop_and_pad_edges() -> None:
    """Test crop and pad util function."""
    slide_dimensions = (1024, 1024)

    def edge_mask(bounds: tuple[int, int, int, int]) -> np.ndarray:
        """Produce a mask of regions outside the slide dimensions."""
        left, top, right, bottom = bounds
        slide_width, slide_height = slide_dimensions
        x, y = np.meshgrid(
            np.arange(left, right),
            np.arange(top, bottom),
            indexing="ij",
        )
        under = np.logical_or(x < 0, y < 0).astype(np.int_)
        over = np.logical_or(x >= slide_width, y >= slide_height).astype(np.int_)
        return under, over

    loc = (-5, -5)
    size = (10, 10)
    bounds = utils.transforms.locsize2bounds(loc, size)
    under, over = edge_mask(bounds)
    _ = -under + over
    region = np.sum(np.meshgrid(np.arange(10, 20), np.arange(10, 20)), axis=0)
    output = utils.image.crop_and_pad_edges(
        bounds=bounds,
        max_dimensions=slide_dimensions,
        region=region,
        pad_mode="constant",
    )

    assert np.all(np.logical_or(output >= 10, output == 0))
    assert output.shape == region.shape

    slide_width, slide_height = slide_dimensions

    loc = (slide_width - 5, slide_height - 5)
    bounds = utils.transforms.locsize2bounds(loc, size)
    _, _ = edge_mask(bounds)
    region = np.sum(np.meshgrid(np.arange(10, 20), np.arange(10, 20)), axis=0)
    output = utils.image.crop_and_pad_edges(
        bounds=bounds,
        max_dimensions=slide_dimensions,
        region=region,
        pad_mode="constant",
    )

    assert np.all(np.logical_or(output >= 10, output == 0))
    assert output.shape == region.shape


def test_crop_and_pad_edges_common_fail_cases() -> None:
    """Test common failure cases for crop_and_pad_edges."""
    bounds = (15, -5, 25, 5)
    slide_dimensions = (10, 10)
    region = np.sum(np.meshgrid(np.arange(10, 20), np.arange(10, 20)), axis=0)
    output = utils.image.crop_and_pad_edges(
        bounds=bounds,
        max_dimensions=slide_dimensions,
        region=region,
        pad_mode="constant",
    )
    assert output.shape == (10, 10)


def test_fuzz_crop_and_pad_edges_output_size() -> None:
    """Fuzz test crop and pad util function output size."""
    rng = np.random.default_rng(0)

    region = np.sum(np.meshgrid(np.arange(10, 20), np.arange(10, 20)), axis=0)

    for _ in range(1000):
        slide_dimensions = (rng.integers(0, 50), rng.integers(0, 50))

        loc = tuple(rng.integers(-5, slide_dimensions[dim] + 5) for dim in range(2))
        size = (10, 10)
        bounds = utils.transforms.locsize2bounds(loc, size)

        output = utils.image.crop_and_pad_edges(
            bounds=bounds,
            max_dimensions=slide_dimensions,
            region=region,
            pad_mode="constant",
        )

        assert output.shape == size


def test_fuzz_crop_and_pad_edges_output_size_no_padding() -> None:
    """Fuzz test crop and pad util function output size with no padding."""
    rng = np.random.default_rng(0)

    for _ in range(1000):
        slide_dimensions = np.array([rng.integers(5, 50) for _ in range(2)])

        loc = np.array(
            [rng.integers(-5, slide_dimensions[dim] + 5) for dim in range(2)],
        )
        size = np.array([10, 10])
        expected = np.maximum(
            size + np.minimum(loc, 0) - np.maximum(loc + size - slide_dimensions, 0),
            0,
        )
        expected = tuple(expected[::-1])
        bounds = utils.transforms.locsize2bounds(loc, size)
        region = np.sum(np.meshgrid(np.arange(10, 20), np.arange(10, 20)), axis=0)
        output = utils.image.crop_and_pad_edges(
            bounds=bounds,
            max_dimensions=slide_dimensions,
            region=region,
            pad_mode=rng.choice(["none", None]),
        )
        assert output.shape == expected


def test_crop_and_pad_edges_negative_max_dims() -> None:
    """Test crop and pad edges for negative max dims."""
    for max_dims in [(-1, 1), (1, -1), (-1, -1)]:
        with pytest.raises(ValueError, match="must be >= 0"):
            utils.image.crop_and_pad_edges(
                bounds=(0, 0, 1, 1),
                max_dimensions=max_dims,
                region=np.zeros((10, 10)),
                pad_mode="constant",
            )

    # Zero dimensions
    utils.image.crop_and_pad_edges(
        bounds=(0, 0, 1, 1),
        max_dimensions=(0, 0),
        region=np.zeros((10, 10)),
        pad_mode="constant",
    )


def test_crop_and_pad_edges_non_positive_bounds_size() -> None:
    """Test crop and pad edges for non positive bound size."""
    with pytest.raises(ValueError, match=r"[bB]ounds.*> 0"):
        # Zero dimensions and negative bounds size
        utils.image.crop_and_pad_edges(
            bounds=(0, 0, -1, -1),
            max_dimensions=(0, 0),
            region=np.zeros((10, 10)),
            pad_mode="constant",
        )

    with pytest.raises(ValueError, match="dimensions must be >= 0"):
        # Zero dimensions and negative bounds size
        utils.image.crop_and_pad_edges(
            bounds=(0, 0, 0, 0),
            max_dimensions=(-1, -1),
            region=np.zeros((10, 10)),
            pad_mode="constant",
        )


def test_normalize_padding_input_dims() -> None:
    """Test that normalize padding error with input dimensions > 1."""
    with pytest.raises(ValueError, match="1 dimensional"):
        utils.image.normalize_padding_size(((0, 0), (0, 0)))


def test_select_device() -> None:
    """Test if correct device is selected for models."""
    device = misc.select_device(on_gpu=True)
    assert device == "cuda"

    device = misc.select_device(on_gpu=False)
    assert device == "cpu"


def test_save_as_json(track_tmp_path: Path) -> None:
    """Test save data to json."""
    # This should be broken up into separate tests!
    # dict with nested dict, list, and np.array
    key_dict = {
        "a1": {"name": "John", "age": 23, "sex": "male"},
        "a2": {"name": "John", "age": 23, "sex": "male"},
    }
    sample = {
        "a": [1, 1, 3, RNG.random((2, 2, 2, 2)), key_dict],
        "b": ["a1", "b1", "c1", {"a3": [1.0, 1, 3, RNG.random((2, 2, 2, 2))]}],
        "c": {
            "a4": {"a5": {"a6": "a7", "c": [1, 1, 3, np.array([4, 5, 6.0])]}},
            "b1": {},
            "c1": [],
            True: [False, None],
        },
        "d": [key_dict, RNG.random((2, 2))],
        "e": RNG.random((16, 2)),
    }
    not_jsonable = {"x86": lambda x: x}
    not_jsonable.update(sample)
    # should fail because key is not of primitive type [str, int, float, bool]
    with pytest.raises(TypeError, match=r".*Key.*.*not jsonified.*"):
        misc.save_as_json(
            data={frozenset(key_dict): sample},
            save_path=track_tmp_path / "sample_json.json",
            exist_ok=True,
        )
    with pytest.raises(TypeError, match=r".*Value.*.*not jsonified.*"):
        misc.save_as_json(
            not_jsonable, track_tmp_path / "sample_json.json", exist_ok=True
        )
    with pytest.raises(TypeError, match=r".*Value.*.*not jsonified.*"):
        misc.save_as_json(
            list(not_jsonable.values()),
            track_tmp_path / "sample_json.json",
            exist_ok=True,
        )
    with pytest.raises(TypeError, match=r"Type.*`data`.*.*must.*dict, list.*"):
        misc.save_as_json(
            RNG.random((2, 2)),
            track_tmp_path / "sample_json.json",
            exist_ok=True,
        )
    # test complex nested dict
    print(sample)
    misc.save_as_json(sample, track_tmp_path / "sample_json.json", exist_ok=True)
    with Path.open(track_tmp_path / "sample_json.json") as fptr:
        read_sample = json.load(fptr)
    # test read because == is useless when value is mutable
    assert read_sample["c"]["a4"]["a5"]["a6"] == "a7"
    assert read_sample["c"]["a4"]["a5"]["c"][-1][-1] == 6

    # Allow parent directories
    misc.save_as_json(sample, track_tmp_path / "foo" / "sample_json.json", parents=True)
    with Path.open(track_tmp_path / "foo" / "sample_json.json") as fptr:
        read_sample = json.load(fptr)
    # test read because == is useless when value is mutable
    assert read_sample["c"]["a4"]["a5"]["a6"] == "a7"
    assert read_sample["c"]["a4"]["a5"]["c"][-1][-1] == 6

    # test complex list of data
    misc.save_as_json(
        list(sample.values()),
        track_tmp_path / "sample_json.json",
        exist_ok=True,
    )
    # test read because == is useless when value is mutable
    with Path.open(track_tmp_path / "sample_json.json") as fptr:
        read_sample = json.load(fptr)
    assert read_sample[-3]["a4"]["a5"]["a6"] == "a7"
    assert read_sample[-3]["a4"]["a5"]["c"][-1][-1] == 6

    # test numpy generic
    misc.save_as_json(
        [np.int32(1), np.float32(2)],
        track_tmp_path / "sample_json.json",
        exist_ok=True,
    )
    misc.save_as_json(
        {"a": np.int32(1), "b": np.float32(2)},
        track_tmp_path / "sample_json.json",
        exist_ok=True,
    )


def test_save_as_json_exists(track_tmp_path: Path) -> None:
    """Test save data to json which already exists."""
    dictionary = {"a": 1, "b": 2}
    misc.save_as_json(dictionary, track_tmp_path / "sample_json.json")
    with pytest.raises(FileExistsError, match="File already exists"):
        misc.save_as_json(dictionary, track_tmp_path / "sample_json.json")
    misc.save_as_json(dictionary, track_tmp_path / "sample_json.json", exist_ok=True)


def test_save_as_json_parents(track_tmp_path: Path) -> None:
    """Test save data to json where parents need to be created and parents is False."""
    dictionary = {"a": 1, "b": 2}
    with pytest.raises(FileNotFoundError, match="No such file or directory"):
        misc.save_as_json(dictionary, track_tmp_path / "foo" / "sample_json.json")


def test_save_yaml_exists(track_tmp_path: Path) -> None:
    """Test save data to yaml which already exists."""
    dictionary = {"a": 1, "b": 2}
    utils.save_yaml(dictionary, track_tmp_path / "sample_yaml.yaml")
    with pytest.raises(FileExistsError, match="File already exists"):
        utils.save_yaml(dictionary, track_tmp_path / "sample_yaml.yaml")
    utils.save_yaml(dictionary, track_tmp_path / "sample_yaml.yaml", exist_ok=True)


def test_save_yaml_parents(track_tmp_path: Path) -> None:
    """Test save data to yaml where parents need to be created."""
    dictionary = {"a": 1, "b": 2}
    with pytest.raises(FileNotFoundError, match="No such file or directory"):
        utils.save_yaml(dictionary, track_tmp_path / "foo" / "sample_yaml.yaml")

    utils.save_yaml(
        dictionary, track_tmp_path / "foo" / "sample_yaml.yaml", parents=True
    )


def test_imread_none_args() -> None:
    """Test imread with wrong input type."""
    img = np.zeros((10, 10, 3))
    with pytest.raises(TypeError):
        utils.imread(img)


def test_detect_pixman() -> None:
    """Test detection of the pixman version.

    Simply check it passes without exception or that it raises
    an EnvironmentError if the version is not detected.

    Any other exception should fail this test.
    """
    try:
        versions, using = utils.env_detection.pixman_versions()
        assert isinstance(using, str)
        assert isinstance(versions, list)
        assert len(versions) > 0
    except OSError:
        pass


def test_detect_gpu() -> None:
    """Test detection of GPU in the current runtime environment.

    Simply check it passes without exception.

    """
    _ = utils.env_detection.has_gpu()


@pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="MPS is only available on Apple Silicon (macOS arm64).",
)
def test_mps_available_on_apple_silicon() -> None:
    """Ensure the uv-installed torch wheel supports MPS on Apple Silicon."""
    assert torch.backends.mps.is_built()
    assert torch.backends.mps.is_available()


def make_simple_dat(centroids: tuple[tuple, tuple] = ((0, 0), (100, 100))) -> dict:
    """Make a simple dat file with cells at provided centroids."""
    polys = [cell_polygon(cent) for cent in centroids]
    return {
        f"ann{i}": {
            "box": poly.bounds,
            "centroid": [poly.centroid.x, poly.centroid.y],
            "contour": np.array(poly.exterior.coords).tolist(),
            "type": i,
        }
        for i, poly in enumerate(polys)
    }


def test_from_dat(track_tmp_path: Path) -> None:
    """Test generating an annotation store from a .dat file."""
    data = make_simple_dat()
    joblib.dump(data, track_tmp_path / "test.dat")
    store = utils.misc.store_from_dat(track_tmp_path / "test.dat", cls=SQLiteStore)
    assert len(store) == 2


def test_dict_store_from_dat(track_tmp_path: Path) -> None:
    """Test generating a DictionaryStore from a .dat file."""
    data = make_simple_dat()
    joblib.dump(data, track_tmp_path / "test.dat")
    store = utils.misc.store_from_dat(track_tmp_path / "test.dat", cls=DictionaryStore)
    assert len(store) == 2


def test_from_dat_type_dict(track_tmp_path: Path) -> None:
    """Test generating an annotation store from a .dat file with a type dict."""
    data = make_simple_dat()
    joblib.dump(data, track_tmp_path / "test.dat")
    store = utils.misc.store_from_dat(
        track_tmp_path / "test.dat",
        typedict={0: "cell0", 1: "cell1"},
    )
    result = store.query(where="props['type'] == 'cell1'")
    assert len(result) == 1


def test_from_dat_transformed(track_tmp_path: Path) -> None:
    """Test generating an annotation store from a .dat file with a transform."""
    data = make_simple_dat()
    joblib.dump(data, track_tmp_path / "test.dat")
    store = utils.misc.store_from_dat(
        track_tmp_path / "test.dat",
        scale_factor=2,
        origin=(50, 50),
    )
    result = store.query(where="props['type'] == 1")
    # check centroid is at 150,150
    poly = next(iter(result.values()))
    assert np.rint(poly.geometry.centroid.x) == 150
    assert np.rint(poly.geometry.centroid.y) == 150


def test_from_multi_head_dat(track_tmp_path: Path) -> None:
    """Test generating an annotation store from a .dat file with multiple heads."""
    head_a = make_simple_dat()
    head_b = make_simple_dat([(200, 200), (300, 300)])
    data = {
        "A": head_a,
        "B": head_b,
        "proc_resolution": {"resolution": 0.5, "units": "mpp"},
        "base_resolution": {"resolution": 0.25, "units": "mpp"},
        "other_meta_data": {"foo": "bar"},
    }
    joblib.dump(data, track_tmp_path / "test.dat")
    store = utils.misc.store_from_dat(track_tmp_path / "test.dat")
    assert len(store) == 4

    result = store.query(where="props['type'] == 'A: 1'")
    assert len(result) == 1


def test_invalid_poly(track_tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Test that invalid polygons are dealt with correctly."""
    coords = [(0, 0), (0, 2), (1, 1), (2, 2), (2, 0), (1, 1), (0, 0)]
    poly = Polygon(coords)
    data = make_simple_dat()
    data["invalid"] = {
        "box": poly.bounds,
        "centroid": [poly.centroid.x, poly.centroid.y],
        "contour": np.array(poly.exterior.coords).tolist(),
        "type": 2,
    }
    joblib.dump(data, track_tmp_path / "test.dat")
    store = utils.misc.store_from_dat(track_tmp_path / "test.dat")

    assert "Invalid geometry found, fix" in caplog.text

    result = store.query(where="props['type'] == 2")
    assert next(iter(result.values())).geometry.is_valid


def test_from_multi_head_dat_type_dict(track_tmp_path: Path) -> None:
    """Test generating a store from a .dat file with multiple heads, with typedict."""
    head_a = make_simple_dat()
    head_b = make_simple_dat([(200, 200), (300, 300)])
    data = {"A": head_a, "B": head_b}
    joblib.dump(data, track_tmp_path / "test.dat")
    store = utils.misc.store_from_dat(
        track_tmp_path / "test.dat",
        typedict={"A": {0: "cell0", 1: "cell1"}, "B": {0: "gland0", 1: "gland1"}},
    )
    assert len(store) == 4

    result = store.query(where="props['type'] == 'gland1'")
    assert len(result) == 1
    result = store.query(where=lambda x: x["type"][0:4] == "cell")
    assert len(result) == 2


def test_fetch_pretrained_weights(track_tmp_path: Path) -> None:
    """Test fetching pretrained weights for a model."""
    model_name = "mobilenet_v3_small-pcam"
    file_path = track_tmp_path / f"{model_name}.pth"
    if file_path.exists():
        file_path.unlink()

    _ = fetch_pretrained_weights(
        model_name="mobilenet_v3_small-pcam", save_path=track_tmp_path
    )

    assert file_path.exists()
    assert file_path.stat().st_size > 0
    file_path.unlink()

    with pytest.raises(ValueError, match="does not exist"):
        fetch_pretrained_weights("abc", track_tmp_path)

    # Test save_path is str
    file_path = fetch_pretrained_weights(model_name, str(track_tmp_path))
    assert Path(file_path).exists()
    assert Path(file_path).stat().st_size > 0


def test_imwrite(track_tmp_path: Path) -> NoReturn:
    """Create a temporary file path."""
    image_path = track_tmp_path / "test_imwrite.jpg"

    # Create a test image
    img = np.ones([100, 100, 3]).astype("uint8") * 255

    # Write the image to file
    utils.misc.imwrite(image_path, img)

    # Check that the file was created
    assert image_path.is_file()

    # Check that the image can be read and has the correct shape
    read_img = cv2.imread(str(image_path))
    assert read_img is not None
    assert read_img.shape == img.shape

    with pytest.raises(IOError, match="Could not write image"):
        utils.misc.imwrite(
            track_tmp_path / "this_folder_does_not_exist" / "test_imwrite.jpg",
            img,
        )


def test_patch_pred_store() -> None:
    """Test patch_pred_store."""
    # Define a mock patch_output
    patch_output = {
        "probabilities": [(0.99, 0.01), (0.01, 0.99), (0.99, 0.01)],
        "predictions": [1, 0, 1],
        "coordinates": [(0, 0, 1, 1), (1, 1, 2, 2), (2, 2, 3, 3)],
        "other": "other",
    }

    store = misc.dict_to_store_patch_predictions(patch_output, (1.0, 1.0))

    # Check that it is an SQLiteStore containing the expected annotations
    assert isinstance(store, SQLiteStore)
    assert len(store) == 3
    for annotation in store.values():
        assert annotation.geometry.area == 1
        assert annotation.properties["type"] in [0, 1]
        assert "other" not in annotation.properties

    patch_output.pop("coordinates")
    # check correct error is raised if coordinates are missing
    with pytest.raises(ValueError, match="coordinates"):
        misc.dict_to_store_patch_predictions(patch_output, (1.0, 1.0))

    patch_output = {
        "predictions": [1, 0, 1],
        "coordinates": [(0, 0, 1, 1), (1, 1, 2, 2), (2, 2, 3, 3)],
        "other": "other",
    }

    store = misc.dict_to_store_patch_predictions(patch_output, (1.0, 1.0))

    # Check that it is an SQLiteStore containing the expected annotations
    assert isinstance(store, SQLiteStore)


def test_patch_pred_store_cdict() -> None:
    """Test patch_pred_store with a class dict."""
    # Define a mock patch_output
    patch_output = {
        "predictions": [1, 0, 1],
        "coordinates": [(0, 0, 1, 1), (1, 1, 2, 2), (2, 2, 3, 3)],
        "probabilities": [[0.1, 0.9], [0.9, 0.1], [0.4, 0.6]],
        "labels": [1, 0, 1],
        "other": "other",
    }
    class_dict = {0: "class0", 1: "class1"}
    store = misc.dict_to_store_patch_predictions(
        patch_output, (1.0, 1.0), class_dict=class_dict
    )

    # Check that it is an SQLiteStore containing the expected annotations
    assert isinstance(store, SQLiteStore)
    assert len(store) == 3
    for annotation in store.values():
        assert annotation.geometry.area == 1
        assert annotation.properties["label"] in ["class0", "class1"]
        assert annotation.properties["type"] in ["class0", "class1"]
        assert "other" not in annotation.properties


def test_patch_pred_store_sf() -> None:
    """Test patch_pred_store with scale factor."""
    # Define a mock patch_output
    patch_output = {
        "predictions": [1, 0, 1],
        "coordinates": [(0, 0, 1, 1), (1, 1, 2, 2), (2, 2, 3, 3)],
        "probabilities": [[0.1, 0.9], [0.9, 0.1], [0.4, 0.6]],
        "labels": [1, 0, 1],
    }
    store = misc.dict_to_store_patch_predictions(patch_output, (2.0, 2.0))

    # Check that its an SQLiteStore containing the expected annotations
    assert isinstance(store, SQLiteStore)
    assert len(store) == 3
    for annotation in store.values():
        assert annotation.geometry.area == 4


def test_patch_pred_store_persist(track_tmp_path: pytest.TempPathFactory) -> None:
    """Test patch_pred_store. and persists store output to a .db file."""
    # Define a mock patch_output
    patch_output = {
        "predictions": [1, 0, 1],
        "coordinates": [(0, 0, 1, 1), (1, 1, 2, 2), (2, 2, 3, 3)],
        "probabilities": [[0.1, 0.9], [0.9, 0.1], [0.4, 0.6]],
        "labels": [1, 0, 1],
    }
    save_path = track_tmp_path / "patch_output" / "output.db"
    save_path.parent.mkdir()

    store_path = misc.dict_to_store_patch_predictions(
        patch_output, (1.0, 1.0), save_path=save_path
    )

    print("Annotation store path: ", store_path)
    assert Path.exists(store_path), "Annotation Store output file does not exist"

    store = SQLiteStore(store_path)

    # Check that its an SQLiteStore containing the expected annotations
    assert isinstance(store, SQLiteStore)
    assert len(store) == 3
    for annotation in store.values():
        assert annotation.geometry.area == 1
        assert annotation.properties["type"] in [0, 1]
        assert "other" not in annotation.properties

    patch_output.pop("coordinates")
    # check correct error is raised if coordinates are missing
    with pytest.raises(ValueError, match="coordinates"):
        misc.dict_to_store_patch_predictions(patch_output, (1.0, 1.0))


def test_patch_pred_store_persist_ext(track_tmp_path: pytest.TempPathFactory) -> None:
    """Test patch_pred_store and ensures the output file extension is `.db`."""
    # Define a mock patch_output
    patch_output = {
        "predictions": [1, 0, 1],
        "coordinates": [(0, 0, 1, 1), (1, 1, 2, 2), (2, 2, 3, 3)],
        "probabilities": [[0.1, 0.9], [0.9, 0.1], [0.4, 0.6]],
        "labels": [1, 0, 1],
    }

    # sends the path of a jpeg source image, expects .db file in the same directory
    save_path = track_tmp_path / "patch_output" / "output.jpeg"
    save_path.parent.mkdir()

    store_path = misc.dict_to_store_patch_predictions(
        patch_output, (1.0, 1.0), save_path=save_path
    )

    print("Annotation store path: ", store_path)
    assert Path.exists(store_path), "Annotation Store output file does not exist"

    store = SQLiteStore(store_path)

    # Check that its an SQLiteStore containing the expected annotations
    assert isinstance(store, SQLiteStore)
    assert len(store) == 3
    for annotation in store.values():
        assert annotation.geometry.area == 1
        assert annotation.properties["type"] in [0, 1]
        assert "other" not in annotation.properties

    patch_output.pop("coordinates")
    # check correct error is raised if coordinates are missing
    with pytest.raises(ValueError, match="coordinates"):
        misc.dict_to_store_patch_predictions(patch_output, (1.0, 1.0))


def test_torch_compile_already_compiled() -> None:
    """Test that torch_compile does not recompile a model that is already compiled."""
    torch_compile_modes = [
        "default",
        "reduce-overhead",
        "max-autotune",
        "max-autotune-no-cudagraphs",
    ]
    current_torch_compile_mode = rcParam["torch_compile_mode"]
    model = torch.nn.Sequential(torch.nn.Linear(10, 10), torch.nn.Linear(10, 10))

    for mode in torch_compile_modes:
        torch._dynamo.reset()
        rcParam["torch_compile_mode"] = mode
        compiled_model = compile_model(model, mode=mode)
        recompiled_model = compile_model(compiled_model, mode=mode)
        assert compiled_model == recompiled_model

    torch._dynamo.reset()
    rcParam["torch_compile_mode"] = current_torch_compile_mode


def test_torch_compile_disable() -> None:
    """Test torch_compile's disable mode."""
    model = torch.nn.Sequential(torch.nn.Linear(10, 10), torch.nn.Linear(10, 10))
    compiled_model = compile_model(model, mode="disable")
    assert model == compiled_model


def test_torch_compile_none() -> None:
    """Test torch_compile with a non-model input."""
    with pytest.raises(ValueError, match=re.escape("`model` must not be None.")):
        compile_model(model=None)


def test_torch_compile_compatibility(caplog: pytest.LogCaptureFixture) -> None:
    """Test if torch-compile compatibility is checked correctly."""
    is_torch_compile_compatible()
    assert "torch.compile" in caplog.text


def test_dict_to_store_semantic_segment() -> None:
    """Tests multipoint behaviour in dict_to_store."""
    test_pred = np.zeros(shape=(224, 224))

    patch_output = {"predictions": test_pred}

    store_ = misc.dict_to_store_semantic_segmentor(
        patch_output=patch_output,
        scale_factor=(1.0, 1.0),
        class_dict=None,
        save_path=None,
        output_type="annotationstore",
    )
    assert len(store_) == 1
    for annotation in store_.values():
        assert annotation.properties["type"] == 0

    # single point
    patch_output["predictions"][100, 100] = 1

    store_ = misc.dict_to_store_semantic_segmentor(
        patch_output=patch_output,
        scale_factor=(1.0, 1.0),
        class_dict=None,
        save_path=None,
        output_type="annotationstore",
    )
    assert len(store_) == 2

    annotations_ = store_.values()

    annotations_geometry_type = [
        str(annotation_.geometry_type) for annotation_ in annotations_
    ]

    assert "Point" in annotations_geometry_type
    assert "Polygon" in annotations_geometry_type

    patch_output["predictions"][110:155, 110:115] = 1

    store_ = misc.dict_to_store_semantic_segmentor(
        patch_output=patch_output,
        scale_factor=(1.0, 1.0),
        class_dict=None,
        save_path=None,
        output_type="annotationstore",
        ignore_index=0,
    )
    assert len(store_) == 2

    annotations_ = store_.values()

    annotations_geometry_type = [
        str(annotation_.geometry_type) for annotation_ in annotations_
    ]

    assert "Point" in annotations_geometry_type
    assert "Polygon" in annotations_geometry_type

    patch_output["predictions"][50, 50] = 1
    patch_output["predictions"][50, 51] = 1

    store_ = misc.dict_to_store_semantic_segmentor(
        patch_output=patch_output,
        scale_factor=(1.0, 1.0),
        class_dict=None,
        save_path=None,
        output_type="annotationstore",
    )
    assert len(store_) == 4
    annotations_ = store_.values()

    annotations_geometry_type = [
        str(annotation_.geometry_type) for annotation_ in annotations_
    ]

    assert "Point" in annotations_geometry_type
    assert "Polygon" in annotations_geometry_type
    assert "Line String" in annotations_geometry_type


def test_dict_to_store_semantic_segment_holes(track_tmp_path: Path) -> None:
    """Tests behaviour of holes in dict_to_store and save_path."""
    test_pred = np.array(
        [
            [0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [1, 1, 0, 1, 1],
            [1, 1, 0, 1, 1],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 0, 0],
        ]
    )

    patch_output = {"predictions": test_pred}

    save_dir_path = track_tmp_path / "tmp"
    save_dir_path.mkdir()

    _ = misc.dict_to_store_semantic_segmentor(
        patch_output=patch_output,
        scale_factor=(1.0, 1.0),
        class_dict={0: "background", 1: "object"},
        save_path=save_dir_path,
        output_type="annotationstore",
    )

    assert save_dir_path.exists()

    store_ = misc.dict_to_store_semantic_segmentor(
        patch_output=patch_output,
        scale_factor=(1.0, 1.0),
        class_dict={0: "background", 1: "object"},
        save_path=None,
        output_type="annotationstore",
    )

    # outer contour and inner contour/hole are now within the same geometry
    object_count = 0
    object_annotation = None
    for annotation in store_.values():
        if annotation.properties["type"] == "object":
            object_count += 1
            object_annotation = annotation
    assert object_count == 1, "There should be one geometry"

    annotations_ = list(store_.values())
    annotations_geometry_type = [
        str(annotation_.geometry_type) for annotation_ in annotations_
    ]
    assert "Polygon" in annotations_geometry_type
    assert "Point" not in annotations_geometry_type

    assert isinstance(object_annotation.geometry_type, GeometryType)

    # Check number of holes
    polygon = object_annotation.geometry
    assert isinstance(polygon, shapely.geometry.polygon.Polygon), (
        "The annotation should be a Polygon"
    )
    assert len(polygon.interiors) == 1, "There should be one hole in the Polygon"


def test_dict_to_store_semantic_segment_multiple_holes() -> None:
    """Tests behaviour of multiple holes in dict_to_store."""
    test_pred = np.array(
        [
            [0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0],
            [1, 1, 0, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 0, 1, 1],
            [1, 1, 0, 1, 1],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 0, 0],
        ]
    )

    patch_output = {"predictions": test_pred}

    store_ = misc.dict_to_store_semantic_segmentor(
        patch_output=patch_output,
        scale_factor=(1.0, 1.0),
        class_dict={0: "background", 1: "object"},
        save_path=None,
        output_type="annotationstore",
    )

    # outer contour and inner contour/hole are now within the same geometry
    object_count = 0
    object_annotation = None
    for annotation in store_.values():
        if annotation.properties["type"] == "object":
            object_count += 1
            object_annotation = annotation
    assert object_count == 1, "There should be one geometry"

    annotations_ = list(store_.values())
    annotations_geometry_type = [
        str(annotation_.geometry_type) for annotation_ in annotations_
    ]
    assert "Polygon" in annotations_geometry_type
    assert "Point" not in annotations_geometry_type

    assert isinstance(object_annotation.geometry_type, GeometryType)

    # Check number of holes
    polygon = object_annotation.geometry
    assert isinstance(polygon, shapely.geometry.polygon.Polygon), (
        "The annotation should be a Polygon"
    )
    assert len(polygon.interiors) == 2, "There should be two holes in the Polygon"


def test_dict_to_store_semantic_segment_no_holes() -> None:
    """Tests behaviour of no holes in dict_to_store."""
    test_pred = np.array(
        [
            [0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 0, 0],
        ]
    )

    patch_output = {"predictions": test_pred}

    store_ = misc.dict_to_store_semantic_segmentor(
        patch_output=patch_output,
        scale_factor=(1.0, 1.0),
        class_dict={0: "background", 1: "object"},
        save_path=None,
        output_type="annotationstore",
    )

    # outer contour and inner contour/hole are now within the same geometry
    object_count = 0
    object_annotation = None
    for annotation in store_.values():
        if annotation.properties["type"] == "object":
            object_count += 1
            object_annotation = annotation
    assert object_count == 1, "There should be one geometry"

    annotations_ = list(store_.values())
    annotations_geometry_type = [
        str(annotation_.geometry_type) for annotation_ in annotations_
    ]
    assert "Polygon" in annotations_geometry_type
    assert "Point" not in annotations_geometry_type

    assert isinstance(object_annotation.geometry_type, GeometryType)

    # Check number of holes
    polygon = object_annotation.geometry
    assert isinstance(polygon, shapely.geometry.polygon.Polygon), (
        "The annotation should be a Polygon"
    )
    assert len(polygon.interiors) == 0, "There should be no holes in the Polygon"


def get_ome_metadata(tiff_path: Path) -> str | None:
    """Extracts the OME metadata string from a TIFF file."""
    with TiffFile(tiff_path) as tif:
        if tif.ome_metadata:
            return tif.ome_metadata
    return None


def assert_ome_metadata_value(
    ome_xml: ET.Element, tag: str, expected_value: str
) -> None:
    """Asserts the value of a specific OME metadata tag (as an attribute)."""
    namespace = "{http://www.openmicroscopy.org/Schemas/OME/2016-06}"
    image_elements = ome_xml.findall(f".//{namespace}Image")
    if image_elements:
        pixels_elements = image_elements[0].findall(f"./{namespace}Pixels")
        if pixels_elements:
            actual_value = pixels_elements[0].get(tag)
            assert actual_value == expected_value, (
                f"Expected attribute '{tag}' to be '{expected_value}', "
                f"but got '{actual_value}'."
            )
            return

    # If we reach here, the tag or attribute was not found
    pytest.fail(f"Attribute '{tag}' not found in OME metadata.")


def test_iwrite_probability_heatmap_as_ome_tiff_errors(track_tmp_path: Path) -> None:
    """Test expected errors in `write_probability_heatmap_as_ome_tiff`."""
    probability = np.zeros(shape=(256, 256, 3))

    # Input image must have 2 (CY) dimensions.
    with pytest.raises(ValueError, match=r".*must have 2 \(YX\).*"):
        misc.write_probability_heatmap_as_ome_tiff(
            image_path=track_tmp_path / "failed_test.tif",
            probability=probability,
        )

    probability = np.zeros(shape=(256, 256, 3))
    probability = torch.from_numpy(probability)

    # Input image must be a NumPy array or a Zarr array.
    with pytest.raises(TypeError, match=r".*must be a NumPy array or a Zarr.*"):
        misc.write_probability_heatmap_as_ome_tiff(
            image_path=track_tmp_path / "failed_test.tif",
            probability=probability,
        )


def test_save_numpy_array_proability_ome_tiff(
    track_tmp_path: Path, source_image: Path
) -> None:
    """Tests saving a basic NumPy array."""
    image_path = track_tmp_path / "numpy_image.ome.tif"
    probability = utils.imread(source_image)
    probability_0 = probability[:, :, 0]
    misc.write_probability_heatmap_as_ome_tiff(
        image_path=image_path,
        probability=probability_0,
        tile_size=(64, 64),
        mpp=(0.5, 0.5),
        levels=2,
        colormap=cv2.COLORMAP_JET,
    )
    assert image_path.is_file()
    saved_img = tifffile.imread(image_path)
    assert probability.shape == saved_img.shape
    assert probability.dtype == saved_img.dtype
    ome_xml = ET.fromstring(get_ome_metadata(image_path))
    assert ome_xml is not None

    assert_ome_metadata_value(ome_xml, "SizeY", str(probability.shape[0]))
    assert_ome_metadata_value(ome_xml, "SizeX", str(probability.shape[1]))
    assert_ome_metadata_value(ome_xml, "SizeC", str(3))
    assert_ome_metadata_value(ome_xml, "DimensionOrder", "XYCZT")
    assert_ome_metadata_value(ome_xml, "PhysicalSizeX", "0.5")
    assert_ome_metadata_value(ome_xml, "PhysicalSizeY", "0.5")
    assert_ome_metadata_value(ome_xml, "PhysicalSizeXUnit", "µm")
    assert_ome_metadata_value(ome_xml, "PhysicalSizeYUnit", "µm")


def test_save_zarr_array_probability_ome_tiff(
    track_tmp_path: Path, source_image: Path
) -> None:
    """Tests saving a Zarr array with uint8 dtype."""
    image_path = track_tmp_path / "zarr_uint8_image.ome.tif"

    img = utils.imread(source_image)
    probability = img[:, 0:200, 0]
    img_zarr = zarr.zeros(shape=probability.shape, dtype=np.uint8)
    img_zarr[:] = probability

    misc.write_probability_heatmap_as_ome_tiff(
        image_path,
        img_zarr,
        tile_size=(32, 32),
        levels=2,
        colormap=cv2.COLORMAP_INFERNO,
    )
    assert image_path.is_file()
    saved_img = tifffile.imread(image_path, squeeze=True)
    assert img_zarr.shape == saved_img.shape[0:2]
    assert img_zarr.dtype == saved_img.dtype
    ome_xml = ET.fromstring(get_ome_metadata(image_path))
    assert ome_xml is not None

    assert_ome_metadata_value(ome_xml, "SizeY", str(img_zarr.shape[0]))
    assert_ome_metadata_value(ome_xml, "SizeX", str(img_zarr.shape[1]))
    assert_ome_metadata_value(ome_xml, "SizeC", str(3))
    assert_ome_metadata_value(ome_xml, "DimensionOrder", "XYCZT")
    assert_ome_metadata_value(ome_xml, "PhysicalSizeX", "0.25")
    assert_ome_metadata_value(ome_xml, "PhysicalSizeY", "0.25")
    assert_ome_metadata_value(ome_xml, "PhysicalSizeXUnit", "µm")
    assert_ome_metadata_value(ome_xml, "PhysicalSizeYUnit", "µm")


@pytest.mark.parametrize(
    ("input_array", "expected_dtype"),
    [
        (np.array([0, 1]), np.bool_),  # Should cast to bool
        (np.array([0, 255]), np.uint8),  # Should cast to uint8
        (np.array([0, 256]), np.uint16),  # Should cast to uint16
        (np.array([0, 70000]), np.uint32),  # Should cast to uint32
        (np.array([0, 2**32]), np.uint64),  # Should cast to uint64
    ],
)
def test_cast_to_min_dtype_numpy(input_array: np.ndarray, expected_dtype: type) -> None:
    """Check expected np array dtype cast_to_min_dtype."""
    result = cast_to_min_dtype(input_array)
    assert isinstance(result, np.ndarray)
    assert result.dtype == expected_dtype


@pytest.mark.parametrize(
    ("input_array", "expected_dtype"),
    [
        (da.from_array(np.array([0, 1])), np.bool_),  # Should cast to bool
        (da.from_array(np.array([0, 255])), np.uint8),  # Should cast to uint8
        (da.from_array(np.array([0, 256])), np.uint16),  # Should cast to uint16
        (da.from_array(np.array([0, 70000])), np.uint32),  # Should cast to uint32
        (da.from_array(np.array([0, 2**32])), np.uint64),  # Should cast to uint64
    ],
)
def test_cast_to_min_dtype_dask(input_array: da.Array, expected_dtype: type) -> None:
    """Check expected dask array dtype cast_to_min_dtype."""
    result = cast_to_min_dtype(input_array)
    assert isinstance(result, da.Array)
    assert result.dtype == expected_dtype


def test_cast_to_min_dtype_numpy_large_value() -> None:
    """Check if return type is changed for large value."""
    large_value = np.array([np.iinfo(np.uint64).max + 1], dtype=object)
    result = cast_to_min_dtype(large_value)
    assert result == large_value
    assert result.dtype == object


def test_process_contours_without_properties() -> None:
    """Test process_contours when properties parameter is None."""
    # Create a simple square contour
    contours = [np.array([[10, 10], [10, 20], [20, 20], [20, 10]])]
    hierarchy = np.array([[[1, -1, -1, -1]]])  # Single outer contour

    annotations = misc.process_contours(
        contours=contours,
        hierarchy=hierarchy,
        scale_factor=(1.0, 1.0),
        properties=None,
    )

    assert len(annotations) == 1
    # When properties is None, base_props should only have "type": "mask"
    assert annotations[0].properties == {"type": "mask"}


def test_process_contours_with_properties() -> None:
    """Test process_contours when custom properties are provided."""
    # Create a simple square contour
    contours = [np.array([[10, 10], [10, 20], [20, 20], [20, 10]])]
    hierarchy = np.array([[[1, -1, -1, -1]]])  # Single outer contour

    custom_props = {"label": "test_label", "confidence": 0.95}

    annotations = misc.process_contours(
        contours=contours,
        hierarchy=hierarchy,
        scale_factor=(1.0, 1.0),
        properties=custom_props,
    )

    assert len(annotations) == 1
    # When properties are provided, base_props should be updated with custom properties
    expected_props = {"type": "mask", "label": "test_label", "confidence": 0.95}
    assert annotations[0].properties == expected_props


def test_returns_numpy_when_fits_in_memory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a NumPy array is returned when the array fits in memory."""
    shape = (10, 10, 3)
    dtype = np.float32
    bytes_needed = np.prod(shape) * np.dtype(dtype).itemsize

    class FakeVM:
        """Mock available memory to be very large."""

        available = bytes_needed * 10

    monkeypatch.setattr(psutil, "virtual_memory", FakeVM)

    arr = create_smart_array(
        shape=shape,
        dtype=dtype,
        memory_threshold=100,  # allow full RAM
        name="test",
        zarr_path=tmp_path / "array.zarr",
    )

    assert isinstance(arr, np.ndarray)
    assert arr.shape == shape
    assert arr.dtype == dtype


def test_tiles_zero_iterations() -> None:
    """Test helper function with zero iterations."""
    in_img = np.zeros((0, 0), dtype=np.uint8)

    tile_size = (32, 32)  # larger than the image
    colormap = 2  # arbitrary valid OpenCV colormap

    tile_iter = _tiles(in_img, tile_size, colormap=colormap, level=0)

    tiles = list(tile_iter)

    assert tiles == []  # no tiles generated


def test_semantic_segmentation_returns_json_dict() -> None:
    """Test for semantic_segmentation QuPath JSON dict."""
    # Fake 4 x 4 prediction map with two classes: 0 and 1
    preds_np = np.array(
        [
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [0, 0, 1, 1],
        ],
        dtype=np.uint8,
    )

    preds = da.from_array(preds_np, chunks=(4, 4))

    layer_list = [0, 1]  # two classes
    scale_factor = (1.0, 1.0)
    class_dict = {0: "Background", 1: "Tumor"}

    qupath_json = _semantic_segmentations_as_qupath_json(
        layer_list=layer_list,
        preds=preds,
        scale_factor=scale_factor,
        class_dict=class_dict,
        save_path=None,
        verbose=False,
    )

    # --- Assert ---
    assert isinstance(qupath_json, dict)
    assert "type" in qupath_json
    assert qupath_json["type"] == "FeatureCollection"
    assert "features" in qupath_json
    assert isinstance(qupath_json["features"], list)
    assert len(qupath_json["features"]) > 0

    for feature in qupath_json["features"]:
        assert feature["properties"]["classification"]["name"] in class_dict.values()
        assert feature["properties"]["classification"]["color"] is not None
        assert feature["name"] in class_dict.values()
        assert feature["class_value"] in class_dict


def test_semantic_segmentation_qupath_json_skips_empty_classes() -> None:
    """Classes with no pixels should be skipped when contour hierarchy is None."""
    preds_np = np.ones((8, 8), dtype=np.uint8)

    qupath_json = _semantic_segmentations_as_qupath_json(
        layer_list=[1, 2],
        preds=da.from_array(preds_np, chunks=(8, 8)),
        scale_factor=(1.0, 1.0),
        class_dict={1: "Stroma", 2: "Tumour"},
        save_path=None,
        verbose=False,
    )

    assert qupath_json["type"] == "FeatureCollection"
    assert len(qupath_json["features"]) == 1
    assert qupath_json["features"][0]["class_value"] == 1
    assert qupath_json["features"][0]["name"] == "Stroma"


def test_semantic_segmentation_qupath_json_preserves_holes() -> None:
    """Nested tissue classes should become holes in the surrounding polygon."""
    preds_np = np.ones((16, 16), dtype=np.uint8)
    preds_np[5:11, 5:11] = 2

    qupath_json = _semantic_segmentations_as_qupath_json(
        layer_list=[1, 2],
        preds=da.from_array(preds_np, chunks=(16, 16)),
        scale_factor=(1.0, 1.0),
        class_dict={1: "Stroma", 2: "Tumour"},
        save_path=None,
        verbose=False,
    )

    stroma = [feat for feat in qupath_json["features"] if feat["class_value"] == 1]
    tumour = [feat for feat in qupath_json["features"] if feat["class_value"] == 2]

    assert len(stroma) == 1
    assert len(tumour) == 1
    stroma_geom = stroma[0]["geometry"]
    assert stroma_geom["type"] == "Polygon"
    assert len(stroma_geom["coordinates"]) == 2
    assert tumour[0]["geometry"]["type"] == "Polygon"
    assert len(tumour[0]["geometry"]["coordinates"]) == 1


def test_dict_to_store_patch_predictions_returns_qupath_json() -> None:
    """Test for dict_to_store_patch_predictions QuPath JSON dict."""
    # Fake patch output
    patch_output = {
        "predictions": np.array([0, 1, 0, 1], dtype=np.uint8),
        "coordinates": np.array(
            [
                [0, 0, 10, 10],
                [10, 0, 20, 10],
                [0, 10, 10, 20],
                [10, 10, 20, 20],
            ]
        ),
        "labels": np.array([0, 1, 0, 1]),
    }

    scale_factor = (1.0, 1.0)
    class_dict = {0: "Background", 1: "Tumor"}

    result = dict_to_store_patch_predictions(
        patch_output=patch_output,
        scale_factor=scale_factor,
        class_dict=class_dict,
        save_path=None,
        output_type="qupath",
        verbose=False,
    )

    assert isinstance(result, dict)

    assert "type" in result
    assert result["type"] == "FeatureCollection"
    assert "features" in result
    assert isinstance(result["features"], list)

    assert len(result["features"]) > 0

    for feature in result["features"]:
        assert feature["type"] == "Feature"
        assert "geometry" in feature
        assert "properties" in feature
        assert "classification" in feature["properties"]
        assert "name" in feature
        assert "class_value" in feature

        assert feature["class_value"] in class_dict
        assert feature["properties"]["classification"]["name"] in class_dict.values()
        assert feature["properties"]["classification"]["color"] is not None


def test_imread_invalid_path() -> None:
    """Test imread with an invalid file path."""
    invalid_path = "non_existent_image.jpg"
    with pytest.raises(
        FileNotFoundError, match=re.escape(f"Image path does not exist: {invalid_path}")
    ):
        imread(invalid_path)


def test_imread_cv2_fails(track_tmp_path: Path) -> None:
    """Test imread when cv2 fails to read an existing image file."""
    # Create a temporary file that exists but contains invalid image data
    tmp_image_path = track_tmp_path / "invalid_image.jpg"
    with tmp_image_path.open("wb") as tmp:
        tmp.write(b"invalid image data")

    try:
        with pytest.raises(
            OSError, match=re.escape(f"Cannot read image: {tmp_image_path}")
        ):
            imread(tmp_image_path)
    finally:
        # Clean up the temporary file
        tmp_image_path.unlink()


def test_pad_contours_with_pad_value() -> None:
    """Test for pad_contours."""
    # Two contours of different lengths
    c1 = np.array([[1, 2], [3, 4]], dtype=np.int32)  # length 2
    c2 = np.array([[5, 6]], dtype=np.int32)  # length 1

    contours = [c1, c2]
    pad_value = -99

    result = pad_contours(contours, pad_value=pad_value)

    # Expected shape: (num_contours, max_len, 2)
    assert result.shape == (2, 2, 2)

    # First contour should be unchanged
    np.testing.assert_array_equal(result[0], c1)

    # Second contour should be padded to length 2
    expected_c2 = np.array([[5, 6], [pad_value, pad_value]], dtype=np.int32)

    np.testing.assert_array_equal(result[1], expected_c2)

    # Ensure dtype is preserved
    assert result.dtype == np.int32


def test_create_smart_array_chunks_auto(track_tmp_path: Path) -> None:
    """Test create_smart_array when chunks is None or auto."""
    shape = (10, 10)
    dtype = np.float32

    # Force fits_in_memory = False by mocking available RAM to 0
    with patch("psutil.virtual_memory") as mock_vm:
        mock_vm.return_value.available = 0

        zarr_path = track_tmp_path / "test.zarr"

        arr = create_smart_array(
            shape=shape,
            dtype=dtype,
            memory_threshold=100,
            name="data",
            zarr_path=zarr_path,
            chunks="auto",  # <-- triggers the branch
        )

    # Verify a Zarr array was created
    assert isinstance(arr, zarr.Array)

    # The key assertion: chunks must equal shape_tuple
    assert arr.chunks == shape


def test_get_zarr_array_from_zarr_array(track_tmp_path: Path) -> None:
    """Test conversion of a zarr.Array to a NumPy array.

    This test covers the branch where the input is a ``zarr.Array``.
    The returned value should contain the same data as the zarr array
    and be converted to a NumPy array.

    Args:
        track_tmp_path (Path):
            Temporary directory supplied by pytest.

    Returns:
        None:
            Assertions verify the expected behavior.

    """
    zarr_path = track_tmp_path / "test.zarr"

    zarr_array = zarr.open(
        str(zarr_path),
        mode="w",
        shape=(3,),
        dtype="int32",
    )
    zarr_array[:] = [1, 2, 3]

    output = get_zarr_array(zarr_array)

    assert isinstance(output, np.ndarray)
    np.testing.assert_array_equal(output, np.asarray([1, 2, 3]))


def test_removes_padded_rows() -> None:
    """Test removes_padded_rows."""
    contour = np.array(
        [
            [1, 2],
            [np.iinfo(np.int32).min, np.iinfo(np.int32).min],
            [3, 4],
        ],
        dtype=np.int32,
    )

    inst_dict = {
        "inst1": {
            "contour": contour,
            "score": 0.9,
        }
    }

    result = remove_padded_values_in_contours(inst_dict)

    expected = np.array([[1, 2], [3, 4]], dtype=np.int32)

    np.testing.assert_array_equal(result["inst1"]["contour"], expected)
    assert result["inst1"]["score"] == 0.9


def test_keeps_rows_with_at_least_one_non_padding_value() -> None:
    """Test with mixed rows to retain padding value."""
    pad = np.iinfo(np.int16).min

    contour = np.array(
        [
            [pad, 5],
            [pad, pad],
        ],
        dtype=np.int16,
    )

    result = remove_padded_values_in_contours({"inst1": {"contour": contour}})

    expected = np.array([[pad, 5]], dtype=np.int16)

    np.testing.assert_array_equal(
        result["inst1"]["contour"],
        expected,
    )


def test_unsigned_integer_contour_is_not_modified() -> None:
    """Test unsigned integer contour."""
    contour = np.array([[1, 2], [3, 4]], dtype=np.uint8)

    result = remove_padded_values_in_contours({"inst1": {"contour": contour}})

    np.testing.assert_array_equal(
        result["inst1"]["contour"],
        contour,
    )


def test_non_2d_contour_is_not_modified() -> None:
    """Test non-2d contour."""
    contour = np.array([1, 2, 3], dtype=np.int32)

    result = remove_padded_values_in_contours({"inst1": {"contour": contour}})

    np.testing.assert_array_equal(
        result["inst1"]["contour"],
        contour,
    )


def test_all_padding_rows_removed() -> None:
    """Tests all padding rows are removed."""
    pad = np.iinfo(np.int32).min

    contour = np.array(
        [
            [pad, pad],
            [pad, pad],
        ],
        dtype=np.int32,
    )

    result = remove_padded_values_in_contours({"inst1": {"contour": contour}})

    assert result["inst1"]["contour"].shape == (0, 2)


def test_returns_new_dict_without_modifying_input() -> None:
    """Tests the output without modifying input."""
    pad = np.iinfo(np.int32).min

    contour = np.array(
        [
            [1, 2],
            [pad, pad],
        ],
        dtype=np.int32,
    )

    inst_dict = {"inst1": {"contour": contour}}

    result = remove_padded_values_in_contours(inst_dict)

    assert result is not inst_dict

    # original remains unchanged
    np.testing.assert_array_equal(
        inst_dict["inst1"]["contour"],
        contour,
    )

    # cleaned result differs
    assert result["inst1"]["contour"].shape == (1, 2)


def test_create_smart_array_with_explicit_chunks(
    monkeypatch: pytest.MonkeyPatch,
    track_tmp_path: Path,
) -> None:
    """Test Zarr allocation when explicit chunks are provided."""

    class FakeVirtualMemory:
        """Minimal stand-in for psutil.virtual_memory()."""

        available = 1

    fake_vm = FakeVirtualMemory()

    def _fake_virtual_memory() -> FakeVirtualMemory:
        """Return fake virtual-memory statistics."""
        return fake_vm

    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        _fake_virtual_memory,
    )

    zarr_path = track_tmp_path / "test.zarr"

    result = create_smart_array(
        shape=(10, 20),
        dtype=np.float32,
        memory_threshold=100.0,
        name="predictions",
        zarr_path=zarr_path,
        chunks=(5, 10),
    )

    assert isinstance(result, zarr.Array)
    assert result.shape == (10, 20)
    assert result.chunks == (5, 10)
