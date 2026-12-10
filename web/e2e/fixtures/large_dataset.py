"""Real-size synthetic dataset for GUI performance tests (published layout, nothing real).

    python web/e2e/fixtures/large_dataset.py <dir>

Two drawings (3010x2296 and 3300x2550 RGB JPEGs like the real SWPC ones), each with 90 SAM-style
masks: organic blobs in a 10x9 grid, neighbours slightly overlapping, outlines of 100-500 vertices
after contour extraction. Masks are streamed into the .npz one member at a time, so building a
drawing needs ~15 MB, not ~600 MB.
"""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from numpy.lib import format as npf
from PIL import Image

from chasm.data.names import sam_mask_name

COLS, ROWS = 10, 9
DRAWINGS = (
    ("boul_neutl_fd_20170101_0330.jpg", "2017", (3010, 2296)),
    ("boul_neutl_fd_20240101_0945.jpg", "2024", (3300, 2550)),
)


def blob(rng: np.random.Generator, shape: tuple[int, int], cx: float, cy: float, r: float):
    """Boolean mask of a wobbly blob: radius varies smoothly with angle (many contour vertices)."""
    h, w = shape
    x0, x1 = max(0, int(cx - 1.6 * r)), min(w, int(cx + 1.6 * r))
    y0, y1 = max(0, int(cy - 1.6 * r)), min(h, int(cy + 1.6 * r))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    ang = np.arctan2(yy - cy, xx - cx)
    k = np.arange(1, 9)
    phase = rng.uniform(0, 2 * np.pi, k.size)
    amp = rng.uniform(0.02, 0.12, k.size) / k
    wob = 1.0 + (amp[:, None, None] * np.sin(k[:, None, None] * ang[None] + phase[:, None, None])).sum(0)
    wob = wob + rng.normal(0, 0.012, wob.shape) * 0  # smooth: noise lives in the angle terms
    inside = np.hypot(xx - cx, yy - cy) < r * wob
    seg = np.zeros(shape, dtype=bool)
    seg[y0:y1, x0:x1] = inside
    return seg


def mask_dict(seg: np.ndarray, point: tuple[float, float]) -> dict:
    ys, xs = np.nonzero(seg)
    x, y = int(xs.min()), int(ys.min())
    return {
        "segmentation": seg,
        "area": int(seg.sum()),
        "bbox": [x, y, int(xs.max()) - x + 1, int(ys.max()) - y + 1],
        "predicted_iou": 0.95,
        "point_coords": [[float(point[0]), float(point[1])]],
        "stability_score": 0.96,
        "crop_box": [0, 0, seg.shape[1], seg.shape[0]],
    }


def write_masks(path: Path, shape: tuple[int, int], seed: int) -> None:
    rng = np.random.default_rng(seed)
    h, w = shape
    cw, ch = w / COLS, h / ROWS
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        i = 0
        for row in range(ROWS):
            for col in range(COLS):
                cx = (col + 0.5) * cw + rng.uniform(-0.04, 0.04) * cw
                cy = (row + 0.5) * ch + rng.uniform(-0.04, 0.04) * ch
                r = min(cw, ch) * rng.uniform(0.34, 0.5)  # radius up to ~half a cell: some overlap
                seg = blob(rng, shape, cx, cy, r)
                item = np.empty((), dtype=object)
                item[()] = mask_dict(seg, (cx, cy))
                with zf.open(f"arr_{i}.npy", "w", force_zip64=True) as fh:
                    npf.write_array(fh, item, allow_pickle=True)
                i += 1


def write_drawing(path: Path, size: tuple[int, int], seed: int) -> None:
    rng = np.random.default_rng(seed)
    w, h = size
    small = rng.integers(180, 255, (h // 16, w // 16, 3), dtype=np.uint8)
    img = Image.fromarray(small, "RGB").resize(size, Image.Resampling.BICUBIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=85)


def main(root: Path) -> None:
    for seed, (name, year, size) in enumerate(DRAWINGS):
        write_drawing(root / "drawings" / year / name, size, seed)
        write_masks(root / "sam_masks" / year / sam_mask_name(name), (size[1], size[0]), seed)
    (root / "tool_selections").mkdir(parents=True, exist_ok=True)
    print(
        json.dumps(
            {
                "drawings": str(root / "drawings"),
                "sam_masks": str(root / "sam_masks"),
                "save_dir": str(root / "tool_selections"),
                "min_area": 5000,
                "max_area": 1_000_000,
            }
        )
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python large_dataset.py <dir>")
    main(Path(sys.argv[1]))
