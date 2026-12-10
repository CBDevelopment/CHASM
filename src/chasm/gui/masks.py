"""Masks on the server: compact storage, display-scale outlines, merge and subtract.

Full-resolution masks (~8 Mpx each) never leave the server. They are kept bit-packed (1 bit per
pixel) and sent to the browser as simplified outlines at display scale.
"""

import logging
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from chasm.data.errors import DataError
from chasm.data.npz import iter_npz
from chasm.data.swpc import SamMask
from chasm.gui.config import AreaFilter, GuiError

log = logging.getLogger(__name__)

Bool2D = npt.NDArray[np.bool_]
Polygon = list[list[int]]
SIMPLIFY_PX = 0.8  # Douglas-Peucker tolerance, in display pixels


@dataclass(frozen=True)
class Outline:
    """What the browser needs to draw and hit-test a mask (display pixels)."""

    polygons: list[Polygon]  # external contours only: holes are filled
    bbox: list[int]  # [x, y, w, h]


@dataclass(frozen=True)
class PackedMask:
    """A bit-packed full-resolution mask plus the metadata that is saved with it."""

    bits: npt.NDArray[np.uint8]
    shape: tuple[int, int]
    area: int
    meta: dict[str, Any] = field(default_factory=dict)  # bbox, predicted_iou, ... (SAM masks)

    @classmethod
    def pack(
        cls, seg: Bool2D, area: int | None = None, meta: dict[str, Any] | None = None
    ) -> "PackedMask":
        h, w = seg.shape
        return cls(
            np.packbits(seg, axis=None),
            (h, w),
            int(seg.sum()) if area is None else int(area),
            meta or {},
        )

    def unpack(self) -> Bool2D:
        h, w = self.shape
        flat = np.unpackbits(self.bits, count=h * w)
        return flat.reshape(h, w).astype(bool)


def to_outline(seg: Bool2D, display: tuple[int, int]) -> Outline:
    """Simplified external contours of `seg`, in pixels of a `display = (width, height)` image.

    The mask is shrunk with nearest-neighbour first (cheap on 8 Mpx), then `RETR_EXTERNAL` keeps
    only outer rings, so a hole is part of the shape and a click inside it hits the mask. Rings
    with fewer than 3 points are dropped; a mask that only has such rings gets its bounding box.
    """
    dw, dh = display
    h, w = seg.shape
    if (w, h) == (dw, dh):
        small = seg.view(np.uint8)
    else:  # nearest neighbour (source = floor(dest * scale), like cv2) by indexing: ~3x faster
        ys = np.minimum((np.arange(dh) * (h / dh)).astype(np.intp), h - 1)
        xs = np.minimum((np.arange(dw) * (w / dw)).astype(np.intp), w - 1)
        small = np.ascontiguousarray(seg[ys[:, None], xs[None, :]]).view(np.uint8)
    contours, _ = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[Polygon] = []
    points: list[Any] = []
    for c in contours:
        points.append(c)
        ring = cv2.approxPolyDP(c, SIMPLIFY_PX, True).reshape(-1, 2)
        if len(ring) >= 3:
            polygons.append([[int(x), int(y)] for x, y in ring.tolist()])
    if not points:
        return Outline([], [0, 0, 0, 0])
    x, y, w, h = cv2.boundingRect(np.concatenate(points))
    if not polygons:  # a speck: draw its box so it can still be hit
        polygons = [[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]]
    return Outline(polygons, [int(x), int(y), int(w), int(h)])


# ------------------------------------------------------------------------ merge and subtract


def merge(masks: list[Bool2D]) -> Bool2D:
    """Logical OR of two or more masks."""
    if len(masks) < 2:
        raise GuiError(422, "need_two_masks", "Need at least two masks to merge.")
    out = masks[0].copy()
    for m in masks[1:]:
        np.logical_or(out, m, out=out)
    return _non_empty(out)


def subtract(first: Bool2D, second: Bool2D) -> Bool2D:
    """`first` without the pixels of `second`."""
    return _non_empty(first & ~second)


def _non_empty(seg: Bool2D) -> Bool2D:
    if not seg.any():
        raise GuiError(422, "empty_result", "The result would be empty, so nothing was created.")
    return seg


# ------------------------------------------------------------------------------- loading


def _member_number(key: str) -> tuple[int, str]:
    m = re.fullmatch(r"arr_(\d+)", key)
    return (int(m.group(1)), key) if m else (1 << 60, key)


def _number(member: str) -> int:
    return _member_number(member.removesuffix(".npy"))[0]


def iter_filtered(
    path: Path,
    area: AreaFilter,
    shape: tuple[int, int] | None = None,
    name: str = "",
    lane: tuple[int, int] | None = None,
) -> Iterator[tuple[int, SamMask]]:
    """`(number, mask)` for each mask in `arr_0..arr_N` order whose stored area passes the filter.

    Members are decoded one at a time, so rejected masks are never kept. `number` is N in
    `arr_N`. If `shape` is given, a kept mask of another shape raises `GuiError` 422.
    `lane=(k, n)` reads only the members with `N % n == k` (for parallel loading).
    """

    def in_lane(member: str) -> bool:
        return lane is None or _number(member) % lane[1] == lane[0]

    for position, (key, value) in enumerate(
        iter_npz(path, sort_key=lambda m: (not in_lane(m), _member_number(m.removesuffix(".npy"))))
    ):
        if not in_lane(key):
            break  # lane members sort first; the rest belong to other lanes
        if not isinstance(value, dict):
            log.warning("%s: member %s is not a mask dict, skipped", path.name, key)
            continue
        try:
            mask = SamMask.from_dict(value, position)
        except DataError:
            log.warning("%s: member %s has no usable segmentation, skipped", path.name, key)
            continue
        if not area.accepts(mask.area):
            continue
        if shape is not None and mask.segmentation.shape != shape:
            raise GuiError(
                422,
                "shape_mismatch",
                f"Mask {key} of {path.name} is {mask.segmentation.shape[1]}x"
                f"{mask.segmentation.shape[0]} but the drawing {name} is {shape[1]}x{shape[0]} "
                "(width x height): the mask file belongs to another image.",
            )
        number = _member_number(key)[0]
        yield (number if number < (1 << 60) else position), mask


@dataclass(frozen=True)
class LoadedMask:
    """A kept SAM mask without its pixels: what the browser needs plus what saving needs."""

    number: int  # N of arr_N
    area: int
    predicted_iou: float | None
    meta: dict[str, Any]
    outline: Outline


def load_masks(
    path: Path,
    area: AreaFilter,
    shape: tuple[int, int],
    name: str,
    display: tuple[int, int],
    workers: int = 4,
) -> list[LoadedMask]:
    """Filtered masks of one file with their outlines, decoded by `workers` threads.

    zlib and OpenCV release the GIL, so lanes of members really run in parallel. Only the outline
    is kept; the pixels are read again from the file when a merge or save needs them.
    """

    def lane(k: int) -> list[LoadedMask]:
        out: list[LoadedMask] = []
        for number, m in iter_filtered(path, area, shape, name, (k, workers)):
            meta = {
                "bbox": m.bbox,
                "point_coords": m.point_coords,
                "stability_score": m.stability_score,
                "crop_box": m.crop_box,
            }
            out.append(
                LoadedMask(
                    number, m.area, m.predicted_iou, meta, to_outline(m.segmentation, display)
                )
            )
        return out

    if workers <= 1:
        return lane(0)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(lane, range(workers)))
    return sorted((m for part in parts for m in part), key=lambda m: m.number)


def read_mask(path: Path, number: int) -> Bool2D:
    """The full-resolution pixels of `arr_<number>` (reads only that member)."""
    wanted = f"arr_{number}"
    for key, value in iter_npz(path, sort_key=lambda m: m.removesuffix(".npy") != wanted):
        if key != wanted or not isinstance(value, dict):
            break
        return SamMask.from_dict(value).segmentation
    raise GuiError(500, "mask_unreadable", f"{path.name} no longer has a usable {wanted}.")
