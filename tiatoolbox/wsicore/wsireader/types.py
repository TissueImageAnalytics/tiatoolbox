"""Define shared types for WSIReader parameters and instances."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict, TypeVar

if TYPE_CHECKING:  # pragma: no cover
    from numbers import Number

    from tiatoolbox.wsicore.wsimeta import WSIMeta

    from .base import WSIReader

# Preserves the concrete reader class passed to WSIReader.open.
WSIReaderInstanceType = TypeVar("WSIReaderInstanceType", bound="WSIReader")


class WSIReaderParams(TypedDict, total=False):
    """Parameters for reading whole slide images.

    Note:
        ``post_proc`` is intentionally omitted; constructors take it as an
        explicit parameter to avoid overlap with ``Unpack[WSIReaderParams]``.
    """

    meta: WSIMeta | None
    mpp: tuple[Number, Number] | Number | None
    power: Number | None
    storage_options: dict  # For FsspecStore


class WSIReaderExtraParams(TypedDict, total=False):
    """Extra kwargs when mpp, power, and post_proc are explicit parameters."""

    meta: WSIMeta | None
    storage_options: dict  # For FsspecStore
