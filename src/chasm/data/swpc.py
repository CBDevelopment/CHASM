"""Loaders and writers for the published CHASM-SWPC data (docs/gui-data-formats.md).

Layout under a data root (each folder is passed in separately, nothing is hardcoded):

    drawings/<year>/boul_neutl_fd_YYYYMMDD_HHMM.jpg
    sam_masks/<year>/YYYY-MM-DDTHH-MM_SAMMask.npz        (or <stem>-SAM_masks.npz from our CLI)
    tool_selections/<year>/DATA-boul_neutl_fd_YYYYMMDD_HHMM.npz   (+ DATA-<stem>.json copy)

Drawings, mask files and annotations are matched by date.
"""

import json
import logging
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from PIL import Image

from chasm.data import images, rle
from chasm.data.errors import DataError
from chasm.data.names import (
    IMAGE_SUFFIXES,
    SAM_MASK_SUFFIXES,
    drawing_time,
    extract_date,
    selection_name,
)
from chasm.data.npz import iter_npz, load_npz, save_npz

log = logging.getLogger(__name__)

MIN_AREA = 5000  # the old GUI's area filter
MAX_AREA = 1_000_000
CONFIDENCES = ("1", "2", "3", "4")
POLARITIES = ("+", "-")
Quality = Literal["Good", "Bad"]
Bool2D = npt.NDArray[np.bool_]


def _year_of(name: str) -> int | None:
    when = drawing_time(name)
    if when:
        return when.year
    date = extract_date(name)
    return int(date[:4]) if date else None


def _scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.ndarray) and value.ndim == 0 else value


# --------------------------------------------------------------------------------------- models


@dataclass(frozen=True)
class Drawing:
    path: Path
    year: int | None
    date: str | None
    time: datetime | None

    @classmethod
    def from_path(cls, path: Path) -> "Drawing":
        return cls(path, _year_of(path.name), extract_date(path.name), drawing_time(path.name))

    @property
    def name(self) -> str:
        return self.path.name


def check_sam_mask_file(path: str | Path) -> int:
    """Validate one SAM mask `.npz` and return how many masks it holds.

    Every member must be a dict with a 2-D boolean `segmentation` and an `area`, all the same
    shape. Read with the restricted unpickler, so a hostile file raises `UnsafePickleError`
    instead of running; any other defect raises `DataError`. A file with no masks is valid
    (SAM found nothing). Only one mask is decoded at a time.
    """
    count = 0
    shape: tuple[int, ...] | None = None
    for key, value in iter_npz(path):
        if not isinstance(value, dict):
            raise DataError(f"member {key} is not a mask dict")
        seg = value.get("segmentation")
        if not isinstance(seg, np.ndarray) or seg.ndim != 2 or seg.dtype != np.bool_:
            raise DataError(f"member {key} has no 2-D boolean segmentation")
        if "area" not in value:
            raise DataError(f"member {key} has no area")
        if shape is not None and seg.shape != shape:
            raise DataError(f"member {key} is {seg.shape}, the others are {shape}")
        shape = seg.shape
        count += 1
    return count


@dataclass(frozen=True, eq=False)
class SamMask:
    """One SAM mask. `segmentation` is a full-resolution bool array `(H, W)`."""

    segmentation: Bool2D
    area: int
    bbox: tuple[int, ...] = ()
    predicted_iou: float | None = None
    point_coords: list[list[float]] = field(default_factory=list)
    stability_score: float | None = None
    crop_box: tuple[int, ...] = ()
    index: int = -1  # position in the source file, kept through filtering

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = -1) -> "SamMask":
        seg = data.get("segmentation")
        if not isinstance(seg, np.ndarray) or seg.ndim != 2:
            raise DataError("Mask has no 2-D segmentation array")
        seg = seg.astype(bool, copy=False)
        area = data.get("area")
        pc = data.get("point_coords")
        return cls(
            segmentation=seg,
            area=int(area) if area is not None else int(seg.sum()),
            bbox=tuple(int(v) for v in data.get("bbox") or ()),
            predicted_iou=_opt_float(data.get("predicted_iou")),
            point_coords=np.asarray(pc, dtype=float).tolist() if pc is not None else [],
            stability_score=_opt_float(data.get("stability_score")),
            crop_box=tuple(int(v) for v in data.get("crop_box") or ()),
            index=index,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"segmentation": self.segmentation, "area": int(self.area)}
        if self.bbox:
            out["bbox"] = list(self.bbox)
        if self.predicted_iou is not None:
            out["predicted_iou"] = self.predicted_iou
        if self.point_coords:
            out["point_coords"] = self.point_coords
        if self.stability_score is not None:
            out["stability_score"] = self.stability_score
        if self.crop_box:
            out["crop_box"] = list(self.crop_box)
        return out


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


@dataclass(frozen=True, eq=False)
class Annotation:
    """One labelled coronal hole. `mask_region` is a `SamMask` or the raw dict from a file."""

    mask_region: SamMask | dict[str, Any]
    confidence: str
    id: str
    flagged: bool = False
    polarity: str = "+"

    def validate(self) -> list[str]:
        problems: list[str] = []
        if self.confidence not in CONFIDENCES:
            problems.append(
                f"confidence must be one of {', '.join(CONFIDENCES)}, got {self.confidence!r}"
            )
        if self.polarity not in POLARITIES:
            problems.append(f"polarity must be '+' or '-', got {self.polarity!r}")
        if self._segmentation() is None:
            problems.append("mask has no segmentation")
        return problems

    def warnings(self) -> list[str]:
        """Things worth telling the labeler about that must not block a save."""
        return ["id is empty"] if not str(self.id).strip() else []

    def _segmentation(self) -> Bool2D | None:
        seg = (
            self.mask_region.segmentation
            if isinstance(self.mask_region, SamMask)
            else self.mask_region.get("segmentation")
        )
        return seg if isinstance(seg, np.ndarray) and seg.ndim == 2 else None

    def _mask_dict(self) -> dict[str, Any]:
        if isinstance(self.mask_region, SamMask):
            return self.mask_region.to_dict()
        return dict(self.mask_region)


@dataclass(frozen=True, eq=False)
class ToolSelection:
    info: list[Annotation]
    sam_detected: int
    true_chs: int
    all_detected: bool
    quality: Quality
    skipped_entries: int = 0  # entries dropped on load (None mask_region/segmentation)


# ---------------------------------------------------------------------------------- SAM masks


def _member_order(member: str) -> tuple[int, str]:
    m = re.fullmatch(r"arr_(\d+)(\.npy)?", member)
    return (int(m.group(1)), member) if m else (1 << 60, member)


def load_sam_masks(
    path: str | Path, *, min_area: int = MIN_AREA, max_area: int = MAX_AREA
) -> list[SamMask]:
    """Masks from a SAM mask file in `arr_0..arr_N` order, keeping `min_area <= area <= max_area`.

    Each kept mask records its position in the file as `index`. Members are decoded one at a
    time, so rejected masks are never held in memory.
    """
    path = Path(path)
    kept: list[SamMask] = []
    for index, (key, value) in enumerate(iter_npz(path, sort_key=_member_order)):
        if not isinstance(value, dict):
            log.warning("%s: member %s is not a mask dict, skipped", path.name, key)
            continue
        try:
            mask = SamMask.from_dict(value, index)
        except DataError:
            log.warning("%s: member %s has no usable segmentation, skipped", path.name, key)
            continue
        if min_area <= mask.area <= max_area:
            kept.append(mask)
    return kept


_MASK_SUFFIXES = SAM_MASK_SUFFIXES


def _date_index(paths: Sequence[Path]) -> dict[str, Path]:
    """Date -> first path by sorted file name (same rule as `get_file_by_date`)."""
    out: dict[str, Path] = {}
    for p in sorted(paths, key=lambda q: q.name):
        date = extract_date(p.name)
        if date is not None:
            out.setdefault(date, p)
    return out


def _walk(root: Path, accept: Any) -> list[Path]:
    if not root.is_dir():
        return []
    return [p for p in root.rglob("*") if p.is_file() and accept(p.name)]


class SamMaskIndex:
    """Date -> SAM mask file under `root`; accepts both published and CLI-produced names."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._by_date: dict[str, Path] = {}
        self.refresh()

    def refresh(self) -> None:
        self._by_date = _date_index(_walk(self.root, lambda n: n.endswith(_MASK_SUFFIXES)))

    def __len__(self) -> int:
        return len(self._by_date)

    def find(self, drawing: Drawing | str | Path) -> Path | None:
        name = drawing.name if isinstance(drawing, Drawing) else Path(drawing).name
        date = extract_date(name)
        return self._by_date.get(date) if date else None

    def load(self, drawing: Drawing | str | Path, **filters: int) -> list[SamMask]:
        path = self.find(drawing)
        if path is None:
            return []
        return load_sam_masks(path, **filters)


# ---------------------------------------------------------------------------- annotations


class ToolSelectionStore:
    """Reads and writes `DATA-<drawing stem>.npz` (+ `.json` copy) under `root/<year>/`."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._by_date: dict[str, Path] = {}
        self.refresh()

    def refresh(self) -> None:
        self._by_date = _date_index(
            _walk(self.root, lambda n: n.startswith("DATA-") and n.endswith(".npz"))
        )

    def files(self) -> dict[str, Path]:
        """Every annotation file under the root, by `YYYY-MM-DD` (first by file name wins)."""
        return dict(self._by_date)

    def path_for(self, drawing: Drawing | str | Path) -> Path:
        """Where `save` writes this drawing's annotations."""
        name = drawing.name if isinstance(drawing, Drawing) else Path(drawing).name
        year = _year_of(name)
        folder = self.root / str(year) if year is not None else self.root
        return folder / selection_name(name)

    def find(self, drawing: Drawing | str | Path) -> Path | None:
        """Existing annotation file for this drawing (matched by date), if any."""
        exact = self.path_for(drawing)
        if exact.is_file():
            return exact
        name = drawing.name if isinstance(drawing, Drawing) else Path(drawing).name
        date = extract_date(name)
        return self._by_date.get(date) if date else None

    def exists(self, drawing: Drawing | str | Path) -> bool:
        return self.find(drawing) is not None

    def load(self, drawing: Drawing | str | Path) -> ToolSelection | None:
        path = self.find(drawing)
        return None if path is None else read_tool_selection(path)

    def save(self, drawing: Drawing | str | Path, selection: ToolSelection) -> Path:
        """Write the published npz schema and a JSON copy; both atomic. Raises `DataError`."""
        problems = _selection_problems(selection)
        if problems:
            raise DataError("Invalid annotations: " + "; ".join(problems))
        npz_path = self.path_for(drawing)
        # Byte-compatible with the published files: key order mask_region, id, confidence,
        # polarity, flagged; and an empty selection is an empty float64 array (np.array([])).
        info: np.ndarray[Any, Any] = np.array([], dtype=np.float64)
        if selection.info:
            info = np.empty(len(selection.info), dtype=object)
            for i, ann in enumerate(selection.info):
                info[i] = {
                    "mask_region": ann._mask_dict(),
                    "id": ann.id,
                    "confidence": ann.confidence,
                    "polarity": ann.polarity,
                    "flagged": bool(ann.flagged),
                }
        all_detected = selection.sam_detected == selection.true_chs
        save_npz(
            npz_path,
            info=info,
            **{
                "SAM Detected": np.array(int(selection.sam_detected)),
                "True CHs": np.array(int(selection.true_chs)),
                "All Detected": np.array(all_detected),
                "Quality": np.array(selection.quality),
            },
        )
        _write_json(npz_path.with_suffix(".json"), selection, all_detected)
        self._by_date[extract_date(npz_path.name) or npz_path.name] = npz_path
        return npz_path


def _selection_problems(selection: ToolSelection) -> list[str]:
    problems = [f"entry {i}: {p}" for i, a in enumerate(selection.info) for p in a.validate()]
    if selection.quality not in ("Good", "Bad"):
        problems.append(f"quality must be 'Good' or 'Bad', got {selection.quality!r}")
    if selection.sam_detected < 0 or selection.true_chs < 0:
        problems.append("counts must not be negative")
    return problems


def read_tool_selection(path: str | Path) -> ToolSelection:
    """Parse one annotation file, skipping entries whose mask is missing (`skipped_entries`)."""
    data = load_npz(path)
    try:
        raw_info = data["info"]
    except KeyError as exc:
        raise DataError(f"{path}: missing 'info'") from exc
    entries = list(raw_info) if isinstance(raw_info, (list, np.ndarray)) else []
    info: list[Annotation] = []
    skipped = 0
    for entry in entries:
        region = entry.get("mask_region") if isinstance(entry, dict) else None
        seg = region.get("segmentation") if isinstance(region, dict) else None
        if not isinstance(region, dict) or not isinstance(seg, np.ndarray) or seg.ndim != 2:
            skipped += 1
            continue
        info.append(
            Annotation(
                mask_region=region,
                confidence=str(_scalar(entry.get("confidence", ""))),
                id=str(_scalar(entry.get("id", ""))),
                flagged=bool(_scalar(entry.get("flagged", False))),
                polarity=str(_scalar(entry.get("polarity", ""))),
            )
        )
    if skipped:
        log.warning(
            "%s: skipped %d entr%s without a mask", path, skipped, "y" if skipped == 1 else "ies"
        )
    quality = str(_scalar(data.get("Quality", "Good")))
    return ToolSelection(
        info=info,
        sam_detected=int(_scalar(data.get("SAM Detected", 0))),
        true_chs=int(_scalar(data.get("True CHs", 0))),
        all_detected=bool(_scalar(data.get("All Detected", False))),
        quality="Bad" if quality == "Bad" else "Good",
        skipped_entries=skipped,
    )


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def _write_json(path: Path, selection: ToolSelection, all_detected: bool) -> None:
    entries = []
    for ann in selection.info:
        region = {k: _json_ready(v) for k, v in ann._mask_dict().items() if k != "segmentation"}
        seg = ann._segmentation()
        assert seg is not None  # validated before saving
        region["segmentation"] = rle.encode(seg)
        entries.append(
            {
                "mask_region": region,
                "id": ann.id,
                "confidence": ann.confidence,
                "polarity": ann.polarity,
                "flagged": bool(ann.flagged),
            }
        )
    doc = {
        "info": entries,
        "SAM Detected": int(selection.sam_detected),
        "True CHs": int(selection.true_chs),
        "All Detected": all_detected,
        "Quality": selection.quality,
    }
    tmp = path.with_name(path.name + ".part")
    try:
        tmp.write_text(json.dumps(doc), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


# ------------------------------------------------------------------------------- drawings


class DrawingsDataset:
    """Every drawing image under `root` (recursive), ordered by date then time then name."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        files = _walk(self.root, lambda n: Path(n).suffix.lower() in IMAGE_SUFFIXES)
        drawings = [Drawing.from_path(p) for p in files]
        self._drawings = sorted(
            drawings, key=lambda d: (d.date or "~", d.time or datetime.max, d.path.name)
        )

    def __len__(self) -> int:
        return len(self._drawings)

    def __getitem__(self, index: int) -> Drawing:
        return self._drawings[index]

    def __iter__(self) -> Iterator[Drawing]:
        return iter(self._drawings)

    def image(self, index: int) -> Image.Image:
        """The drawing decoded as RGB, upright per its EXIF orientation (as SAM saw it)."""
        try:
            with Image.open(self._drawings[index].path) as im:
                return images.to_rgb(im)
        except OSError as exc:
            raise DataError(f"Cannot read image {self._drawings[index].path}: {exc}") from exc

    def size(self, index: int) -> tuple[int, int]:
        """`(width, height)` from the image header, without decoding pixels."""
        try:
            with Image.open(self._drawings[index].path) as im:
                return images.oriented_size(im)
        except OSError as exc:
            raise DataError(f"Cannot read image {self._drawings[index].path}: {exc}") from exc


# ------------------------------------------------------------------------------------ study


class Study:
    """Drawings joined with their SAM mask file and annotation file, matched by date."""

    def __init__(
        self,
        drawings_root: str | Path,
        sam_root: str | Path,
        selections_root: str | Path,
    ) -> None:
        self.drawings = DrawingsDataset(drawings_root)
        self.masks = SamMaskIndex(sam_root)
        self.selections = ToolSelectionStore(selections_root)

    def __len__(self) -> int:
        return len(self.drawings)

    def items(self) -> Iterator[tuple[Drawing, Path | None, Path | None]]:
        for drawing in self.drawings:
            yield drawing, self.masks.find(drawing), self.selections.find(drawing)

    def next_unannotated(self, from_index: int = 0) -> int | None:
        """Index of the first drawing at or after `from_index` with no annotation file."""
        for i in range(max(from_index, 0), len(self.drawings)):
            if not self.selections.exists(self.drawings[i]):
                return i
        return None
