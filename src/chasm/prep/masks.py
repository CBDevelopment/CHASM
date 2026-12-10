"""Tool selections -> whole-disk training masks (paper section 3.4).

Method: find the solar disk drawn on the SWPC sheet with a Hough circle (centre, radius `rc`),
OR-merge every selected SAM region, crop the result to the square of side `2*rc` around the
circle, scale it so the drawn limb has the radius `r_o` of the SDO frame, and zero-pad to the
frame. The preprocessed SDO maps put the limb at `size / 2.2` pixels from the centre (0.1 solar
radii of padding on each side), so `r_o = size / 2.2` (232.7 px for 512).

Imports OpenCV, so it is not part of the lean `prep.sdo`. All file reading goes through
`chasm.data`.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image

from chasm.data import images
from chasm.data.npz import save_npy
from chasm.data.swpc import ToolSelection, read_tool_selection
from chasm.prep.errors import PrepError

log = logging.getLogger(__name__)

SIZE = 512
FRAME_PADDING = 0.1  # solar radii of margin between the limb and the SDO frame edge
Mask = npt.NDArray[np.uint8]
Rgb = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class HoughParams:
    """Settings of the disk detector. Tuned on the 1448 SWPC drawings (see `find_disk`)."""

    work_size: int = 1000  # longest side (px) the drawing is shrunk to before detection
    blur: float = 1.5  # Gaussian sigma on the shrunk image
    dp: float = 1.0
    param1: float = 100.0  # Canny high threshold
    param2: float = 0.9  # accumulator threshold (HOUGH_GRADIENT_ALT: circle "perfectness" 0-1)
    min_radius: float = 0.30  # of the shorter image side
    max_radius: float = 0.50
    refine: bool = True  # least-squares fit of the dark limb line at full resolution
    refine_band: float = 0.012  # half width of the search ring, as a fraction of the radius
    dark: int = 140  # gray level below which a pixel counts as ink when refining


@dataclass(frozen=True)
class Disk:
    """The drawn solar disk in image pixels (x right, y down; pixel centres at integers)."""

    cx: float
    cy: float
    r: float


def limb_radius(size: int = SIZE) -> float:
    """`r_o`: the limb radius in an SDO frame of `size` px (0.1 R_sun padding)."""
    return size / (2 * (1 + FRAME_PADDING))


def find_disk(image_rgb: Rgb, params: HoughParams | None = None) -> Disk:
    """Detect the circle the forecaster drew around the sun. Raises `PrepError` if none found."""
    p = params or HoughParams()
    gray = np.asarray(cv2.cvtColor(np.ascontiguousarray(image_rgb), cv2.COLOR_RGB2GRAY), np.uint8)
    h, w = gray.shape
    scale = min(1.0, p.work_size / max(h, w))
    small = (
        cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1
        else gray
    )
    small = cv2.GaussianBlur(small, (0, 0), p.blur)
    short = min(small.shape)
    circles = cv2.HoughCircles(
        small,
        cv2.HOUGH_GRADIENT_ALT,
        p.dp,
        float(short),
        param1=p.param1,
        param2=p.param2,
        minRadius=int(p.min_radius * short),
        maxRadius=int(p.max_radius * short),
    )
    if circles is None:
        raise PrepError("no solar disk found in the drawing")
    x, y, r = (float(v) / scale for v in circles[0][0])
    disk = Disk(x, y, r)
    return _refine(gray, disk, p) if p.refine else disk


def _refine(gray: npt.NDArray[np.uint8], disk: Disk, p: HoughParams) -> Disk:
    """Least-squares circle through the dark pixels of the limb line near the Hough circle."""
    h, w = gray.shape
    cx, cy, r = disk.cx, disk.cy, disk.r
    for band in (p.refine_band * r, 0.4 * p.refine_band * r):
        pad = int(r + band) + 2
        x0, x1 = max(int(cx) - pad, 0), min(int(cx) + pad + 1, w)
        y0, y1 = max(int(cy) - pad, 0), min(int(cy) + pad + 1, h)
        ys, xs = np.nonzero(gray[y0:y1, x0:x1] < p.dark)
        xs = xs + x0
        ys = ys + y0
        dist = np.hypot(xs - cx, ys - cy)
        keep = np.abs(dist - r) <= band
        if keep.sum() < 200:
            return disk
        fx, fy = xs[keep].astype(np.float64), ys[keep].astype(np.float64)
        # Kasa fit: x^2 + y^2 = 2ax + 2by + c
        a_mat = np.column_stack([2 * fx, 2 * fy, np.ones_like(fx)])
        sol, *_ = np.linalg.lstsq(a_mat, fx**2 + fy**2, rcond=None)
        ncx, ncy = float(sol[0]), float(sol[1])
        nr = float(np.sqrt(sol[2] + ncx**2 + ncy**2))
        if not (
            np.isfinite(nr) and abs(nr - r) < 0.05 * r and np.hypot(ncx - cx, ncy - cy) < 0.05 * r
        ):
            return disk
        cx, cy, r = ncx, ncy, nr
    return Disk(cx, cy, r)


def merge_selections(
    annotation: ToolSelection, *, include_flagged: bool = True
) -> npt.NDArray[np.bool_] | None:
    """OR of every selection's full-size `segmentation`; None when nothing is selected."""
    merged: npt.NDArray[np.bool_] | None = None
    for entry in annotation.info:
        if entry.flagged and not include_flagged:
            continue
        mask_region = entry.mask_region
        seg = (
            mask_region.get("segmentation")
            if isinstance(mask_region, dict)
            else mask_region.segmentation
        )
        if not isinstance(seg, np.ndarray) or seg.ndim != 2:
            continue
        seg = seg.astype(bool, copy=False)
        if merged is None:
            merged = seg.copy()
        elif merged.shape != seg.shape:
            raise PrepError(f"selections differ in size: {merged.shape} vs {seg.shape}")
        else:
            merged |= seg
    return merged


def crop_square(mask: npt.NDArray[np.bool_], disk: Disk) -> npt.NDArray[np.bool_]:
    """The square `[cx-r, cx+r] x [cy-r, cy+r]` of `mask`, zero-padded where it leaves the image."""
    side = max(round(2 * disk.r), 1)
    x0 = round(disk.cx - disk.r)
    y0 = round(disk.cy - disk.r)
    out = np.zeros((side, side), dtype=bool)
    h, w = mask.shape
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + side, w), min(y0 + side, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = mask[sy0:sy1, sx0:sx1]
    return out


def to_frame(square: npt.NDArray[np.bool_], size: int = SIZE) -> Mask:
    """Scale the disk square to `2*r_o` px (area average, then `>= 0.5`) and pad to `size`."""
    n = round(2 * limb_radius(size))
    scaled = cv2.resize(square.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    frame = np.zeros((size, size), dtype=np.uint8)
    off = (size - n) // 2
    frame[off : off + n, off : off + n] = scaled >= 0.5
    return frame


def selections_to_mask(
    annotation: ToolSelection,
    disk: Disk,
    size: int = SIZE,
    *,
    include_flagged: bool = True,
) -> Mask:
    """The binary `(size, size)` uint8 training mask for one annotated drawing."""
    merged = merge_selections(annotation, include_flagged=include_flagged)
    if merged is None:
        return np.zeros((size, size), dtype=np.uint8)
    return to_frame(crop_square(merged, disk), size)


@dataclass(frozen=True)
class BuiltMask:
    mask: Mask
    disk: Disk


def build_mask(
    drawing_path: str | Path,
    annotation_path: str | Path,
    *,
    size: int = SIZE,
    include_flagged: bool = True,
    params: HoughParams | None = None,
) -> BuiltMask:
    """Drawing + annotation file -> training mask. Raises `PrepError` (or `DataError`)."""
    try:
        with Image.open(drawing_path) as im:
            rgb = np.asarray(images.to_rgb(im))
    except OSError as exc:
        raise PrepError(f"cannot read drawing {Path(drawing_path).name}: {exc}") from exc
    disk = find_disk(rgb, params)
    annotation = read_tool_selection(annotation_path)
    merged = merge_selections(annotation, include_flagged=include_flagged)
    if merged is not None and merged.shape != rgb.shape[:2]:
        raise PrepError(
            f"annotation is {merged.shape[1]}x{merged.shape[0]} but the drawing is "
            f"{rgb.shape[1]}x{rgb.shape[0]}"
        )
    mask = (
        np.zeros((size, size), dtype=np.uint8)
        if merged is None
        else to_frame(crop_square(merged, disk), size)
    )
    return BuiltMask(mask, disk)


def save_mask(path: str | Path, mask: Mask, *, zenodo_layout: bool = False) -> Path:
    """Atomic `.npy`: binary uint8 `(size, size)`, or Zenodo's `(size, size, 1)` int16."""
    data: Any = mask[:, :, None].astype(np.int16) if zenodo_layout else mask.astype(np.uint8)
    return save_npy(path, data)


__all__ = [
    "BuiltMask",
    "Disk",
    "HoughParams",
    "PrepError",
    "build_mask",
    "crop_square",
    "find_disk",
    "limb_radius",
    "merge_selections",
    "save_mask",
    "selections_to_mask",
    "to_frame",
]
