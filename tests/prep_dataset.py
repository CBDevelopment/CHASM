"""Synthetic drawings with a drawn solar disk and matching annotations, for the prep tests.

The drawing is `WIDTH x HEIGHT`, white, with a black circle of radius `RADIUS` centred on
`CENTER`; selections are filled rectangles in drawing pixels. Everything is written through
`chasm.data` (annotations via `ToolSelectionStore.save`).
"""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from chasm.data.swpc import Annotation, ToolSelection, ToolSelectionStore

WIDTH, HEIGHT = 400, 300
CENTER = (200, 150)  # (x, y)
RADIUS = 110


def drawing_array(center: tuple[int, int] = CENTER, radius: int = RADIUS) -> Any:
    img = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    cv2.circle(img, center, radius, (0, 0, 0), 3, lineType=cv2.LINE_AA)
    return img


def write_drawing(root: Path, date: str, time: str = "0330", **kwargs: Any) -> Path:
    stamp = date.replace("-", "")
    path = root / date[:4] / f"boul_neutl_fd_{stamp}_{time}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(drawing_array(**kwargs), "RGB").save(path)
    return path


def rect(rows: tuple[int, int], cols: tuple[int, int]) -> Any:
    seg = np.zeros((HEIGHT, WIDTH), dtype=bool)
    seg[rows[0] : rows[1], cols[0] : cols[1]] = True
    return seg


def annotation(*segs: Any, flagged: tuple[bool, ...] = ()) -> ToolSelection:
    info = [
        Annotation(
            mask_region={"segmentation": seg},
            confidence="3",
            id=str(i),
            flagged=flagged[i] if i < len(flagged) else False,
            polarity="+",
        )
        for i, seg in enumerate(segs)
    ]
    return ToolSelection(
        info=info, sam_detected=len(segs), true_chs=len(segs), all_detected=True, quality="Good"
    )


def write_annotation(root: Path, drawing: Path, selection: ToolSelection) -> Path:
    return ToolSelectionStore(root).save(drawing, selection)
