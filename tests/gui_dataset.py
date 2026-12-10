"""A tiny synthetic CHASM-SWPC dataset in the PUBLISHED layout, for GUI tests.

Used by the backend tests (`make_dataset(tmp_path)`) and by the Playwright suite:

    python tests/gui_dataset.py <dir>      # writes <dir>/{drawings,sam_masks,tool_selections}

All writing goes through `chasm.data` (run it with `uv run`), like the rest of the code base.

Layout (three drawings; the middle one is already annotated):

    drawings/2017/boul_neutl_fd_20170101_0330.jpg
    drawings/2017/boul_neutl_fd_20170102_0445.jpg      <- has tool_selections/2017/DATA-....npz
    drawings/2024/boul_neutl_fd_20240101_0945.jpg
    sam_masks/<year>/YYYY-MM-DDTHH-MM_SAMMask.npz      (keys arr_0..arr_5, pickled dicts)

Every drawing is 200x150 (width x height) and has six SAM masks. With the area filter
`FIXTURE_MIN_AREA..FIXTURE_MAX_AREA` four of them are kept:

    arr_0  rows 10:50,  cols 10:60    area 2000   overlaps arr_1
    arr_1  rows 30:70,  cols 40:90    area 2000   overlaps arr_0 (the overlap is 20 x 20)
    arr_2  rows 80:120, cols 100:150  area 2000
    arr_3  rows 90:140, cols 20:70, with a hole (rows 105:125, cols 35:55): area 2100
    arr_4  rows 140:144, cols 150:155 area 20       below FIXTURE_MIN_AREA, always filtered out
    arr_5  rows 0:150, cols 0:100     area 15000    above FIXTURE_MAX_AREA, always filtered out
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from chasm.data.names import sam_mask_name, selection_name
from chasm.data.npz import save_npz

FIXTURE_MIN_AREA = (
    100  # pass as --min-area / AreaFilter(min_area=...); the default (5000) is too big
)
FIXTURE_MAX_AREA = 10_000  # likewise --max-area
WIDTH, HEIGHT = 200, 150

# (name, year, annotated)
DRAWINGS = (
    ("boul_neutl_fd_20170101_0330.jpg", "2017", False),
    ("boul_neutl_fd_20170102_0445.jpg", "2017", True),
    ("boul_neutl_fd_20240101_0945.jpg", "2024", False),
)

# (row0, row1, col0, col1, holes)
_RECTS: tuple[tuple[int, int, int, int, tuple[tuple[int, int, int, int], ...]], ...] = (
    (10, 50, 10, 60, ()),
    (30, 70, 40, 90, ()),
    (80, 120, 100, 150, ()),
    (90, 140, 20, 70, ((105, 125, 35, 55),)),
    (140, 144, 150, 155, ()),
    (0, 150, 0, 100, ()),
)
KEPT_MASKS = 4  # arr_0..arr_3 pass the filter


@dataclass(frozen=True)
class Dataset:
    drawings: Path
    sam_masks: Path
    save_dir: Path


def mask_array(index: int) -> np.ndarray[Any, np.dtype[np.bool_]]:
    r0, r1, c0, c1, holes = _RECTS[index]
    seg = np.zeros((HEIGHT, WIDTH), dtype=bool)
    seg[r0:r1, c0:c1] = True
    for h0, h1, k0, k1 in holes:
        seg[h0:h1, k0:k1] = False
    return seg


def mask_dict(index: int) -> dict[str, Any]:
    seg = mask_array(index)
    r0, r1, c0, c1, _ = _RECTS[index]
    return {
        "segmentation": seg,
        "area": int(seg.sum()),
        "bbox": [c0, r0, c1 - c0, r1 - r0],
        "predicted_iou": 0.9 + index / 100,
        "point_coords": [[float(c0 + 1), float(r0 + 1)]],
        "stability_score": 0.95,
        "crop_box": [0, 0, WIDTH, HEIGHT],
    }


def _object_array(items: list[Any]) -> np.ndarray[Any, np.dtype[np.object_]]:
    arr = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        arr[i] = item
    return arr


def _zero_d(obj: Any) -> np.ndarray[Any, np.dtype[np.object_]]:
    arr = np.empty((), dtype=object)
    arr[()] = obj
    return arr


def _write_drawing(path: Path, seed: int) -> None:
    img = np.full((HEIGHT, WIDTH, 3), 235, dtype=np.uint8)
    for i in range(4):  # visible blobs where the kept masks are
        r0, r1, c0, c1, _ = _RECTS[i]
        shade = 60 + 40 * ((i + seed) % 3)
        img[r0:r1, c0:c1] = (shade, 90, 160 - shade // 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, "RGB").save(path, "JPEG", quality=92)


def _write_annotation(path: Path) -> None:
    """The published schema: one annotation made from arr_0."""
    region = mask_dict(0)
    entry = {
        "mask_region": region,
        "id": "87",
        "confidence": "3",
        "polarity": "-",
        "flagged": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(
        path,
        **{
            "info": _object_array([entry]),
            "SAM Detected": np.array(1),
            "True CHs": np.array(1),
            "All Detected": np.array(True),
            "Quality": np.array("Good"),
        },
    )
    path.with_suffix(".json").write_text(
        json.dumps({"elapsed_seconds": 12.5, "selected_at": "2026-01-01T00:00:00Z"}),
        encoding="utf-8",
    )


def make_dataset(root: Path) -> Dataset:
    root = Path(root)
    drawings, sam, saves = root / "drawings", root / "sam_masks", root / "tool_selections"
    saves.mkdir(parents=True, exist_ok=True)
    for seed, (name, year, annotated) in enumerate(DRAWINGS):
        _write_drawing(drawings / year / name, seed)
        members = {f"arr_{i}": _zero_d(mask_dict(i)) for i in range(len(_RECTS))}
        out = sam / year / sam_mask_name(name)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_npz(out, **members)
        if annotated:
            _write_annotation(saves / year / selection_name(name))
    return Dataset(drawings, sam, saves)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python tests/gui_dataset.py <dir>")
    ds = make_dataset(Path(sys.argv[1]))
    print(
        json.dumps(
            {
                "drawings": str(ds.drawings),
                "sam_masks": str(ds.sam_masks),
                "save_dir": str(ds.save_dir),
                "min_area": FIXTURE_MIN_AREA,
                "max_area": FIXTURE_MAX_AREA,
            }
        )
    )
