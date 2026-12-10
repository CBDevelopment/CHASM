"""The one annotation session: cursor, cached drawings, payloads, merge/subtract, save."""

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from chasm.data.errors import DataError
from chasm.data.swpc import Annotation, DrawingsDataset, SamMask, ToolSelection
from chasm.gui import masks as masklib
from chasm.gui.config import GuiConfig, GuiError
from chasm.gui.imaging import Display, display_for, render_jpeg
from chasm.gui.masks import Bool2D, Outline, PackedMask
from chasm.gui.store import AnnotationStore, MaskFiles

log = logging.getLogger(__name__)

CACHE_SIZE = 3  # drawings whose masks stay in memory (bit-packed, ~1 MB per mask)


@dataclass
class MaskRec:
    """One mask of a drawing. SAM masks keep only their outline and re-read the pixels from
    `source` (file, N of arr_N) when needed; derived masks hold their pixels bit-packed."""

    id: str
    area: int
    outline: Outline
    predicted_iou: float | None = None
    derived: bool = False
    hidden: bool = False  # consumed by merge/subtract, or only referenced by a saved annotation
    meta: dict[str, Any] = field(default_factory=dict)
    packed: PackedMask | None = None
    source: tuple[Path, int] | None = None

    def pixels(self) -> Bool2D:
        if self.packed is not None:
            return self.packed.unpack()
        assert self.source is not None
        return masklib.read_mask(*self.source)


@dataclass
class DrawingState:
    index: int
    name: str
    display: Display
    masks: dict[str, MaskRec]
    warnings: list[str]
    next_derived: int = 1
    jpeg: bytes | None = None
    existing: dict[str, Any] | None = None  # cached payload of the saved annotation
    existing_loaded: bool = False


@dataclass(frozen=True)
class SaveItem:
    mask_id: str
    confidence: str
    id: str
    polarity: str
    flagged: bool


@dataclass(frozen=True)
class SaveData:
    annotations: list[SaveItem]
    true_chs: int
    no_ch: bool
    quality: str
    elapsed_seconds: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


class Session:
    def __init__(self, config: GuiConfig) -> None:
        self.config = config
        self.drawings = DrawingsDataset(config.drawings)
        self.mask_files = MaskFiles(config.sam_masks)
        self.store = AnnotationStore(config.save_dir)
        self.current: int | None = None
        self._cache: OrderedDict[int, DrawingState] = OrderedDict()
        self._lock = threading.RLock()

    # ------------------------------------------------------------------------ navigation

    @property
    def total(self) -> int:
        return len(self.drawings)

    def info(self) -> dict[str, Any]:
        with self._lock:
            self.store.refresh()
            self.mask_files.refresh()
            done = self.store.count_done(list(self.drawings))
            return {
                "total": self.total,
                "done": done,
                "config": {
                    "min_area": self.config.area.min_area,
                    "max_area": self.config.area.max_area,
                },
                "current": self.current,
            }

    def _check(self, index: int) -> None:
        if not 0 <= index < self.total:
            raise GuiError(404, "unknown_drawing", f"There is no drawing {index}.")

    def next(self, from_: int | None) -> DrawingState | None:
        """The first drawing after `from_` (or from the start) with no saved annotation."""
        with self._lock:
            start = 0 if from_ is None else max(from_ + 1, 0)
            for i in range(start, self.total):
                if not self.store.is_done(self.drawings[i]):
                    return self._open(i)
            return None

    def previous(self, from_: int) -> DrawingState:
        """The drawing before `from_`, done or not; stays on the first one."""
        with self._lock:
            if self.total == 0:
                raise GuiError(404, "unknown_drawing", "There are no drawings.")
            return self._open(max(min(from_, self.total) - 1, 0))

    def open(self, index: int) -> DrawingState:
        with self._lock:
            self._check(index)
            return self._open(index)

    def _open(self, index: int) -> DrawingState:
        state = self._cache.get(index)
        if state is None:
            state = self._load(index)
            self._cache[index] = state
            while len(self._cache) > CACHE_SIZE:
                oldest = next(iter(self._cache))
                if oldest == index:
                    break
                del self._cache[oldest]
        self._cache.move_to_end(index)
        self.current = index
        return state

    # ---------------------------------------------------------------------------- loading

    def _load(self, index: int) -> DrawingState:
        drawing = self.drawings[index]
        try:
            width, height = self.drawings.size(index)
        except DataError as exc:
            raise GuiError(422, "bad_image", str(exc), index) from exc
        display = display_for(width, height, self.config.display_edge)
        path, warnings = self.mask_files.find(drawing)
        if path is None:
            raise GuiError(
                422,
                "no_mask_file",
                f"No SAM mask file for {drawing.name} (matched by date) under "
                f"{self.config.sam_masks}.",
                index,
            )
        recs: dict[str, MaskRec] = {}
        try:
            for m in masklib.load_masks(
                path,
                self.config.area,
                (height, width),
                drawing.name,
                (display.display_width, display.display_height),
            ):
                recs[f"m{m.number}"] = MaskRec(
                    f"m{m.number}",
                    m.area,
                    m.outline,
                    m.predicted_iou,
                    meta=m.meta,
                    source=(path, m.number),
                )
        except GuiError as exc:
            raise GuiError(exc.status, exc.code, exc.message, index) from exc
        except DataError as exc:
            raise GuiError(422, "bad_mask_file", f"{path.name}: {exc}", index) from exc
        return DrawingState(index, drawing.name, display, recs, warnings)

    # ---------------------------------------------------------------------------- payloads

    def payload(self, state: DrawingState) -> dict[str, Any]:
        d = self.drawings[state.index]
        disp = state.display
        with self._lock:
            return {
                "index": state.index,
                "name": d.name,
                "year": str(d.year) if d.year is not None else "",
                "date": d.date or "",
                "time": f"{d.time:%H:%M}" if d.time else None,
                "width": disp.width,
                "height": disp.height,
                "display_width": disp.display_width,
                "display_height": disp.display_height,
                "scale": disp.scale,
                "image_url": f"/api/drawings/{state.index}/image",
                "masks": [_mask_payload(r) for r in state.masks.values() if not r.hidden],
                "existing": self._existing(state),
                "warnings": list(state.warnings),
            }

    def image(self, index: int) -> bytes:
        with self._lock:
            state = self.open(index)
            if state.jpeg is None:
                try:
                    state.jpeg, _ = render_jpeg(self.drawings[index].path, self.config.display_edge)
                except DataError as exc:
                    raise GuiError(422, "bad_image", str(exc), index) from exc
            return state.jpeg

    def _existing(self, state: DrawingState) -> dict[str, Any] | None:
        if state.existing_loaded:
            return state.existing
        saved = self.store.load(self.drawings[state.index])
        state.existing_loaded = True
        if saved is None:
            state.existing = None
            return None
        shape = (state.display.height, state.display.width)
        annotations: list[dict[str, Any]] = []
        for a in saved.selection.info:
            region = a.mask_region
            seg = region.segmentation if isinstance(region, SamMask) else region["segmentation"]
            if seg.shape != shape:
                state.warnings.append(
                    f"A saved annotation ({a.id!r}) has a mask of another size and was skipped."
                )
                continue
            annotations.append(
                {
                    "mask": _mask_payload(self._match_or_register(state, seg)),
                    "confidence": a.confidence,
                    "id": a.id,
                    "polarity": a.polarity,
                    "flagged": a.flagged,
                }
            )
        state.existing = {
            "annotations": annotations,
            "true_chs": saved.selection.true_chs,
            "quality": saved.selection.quality,
            "elapsed_seconds": saved.elapsed_seconds,
        }
        return state.existing

    def _match_or_register(self, state: DrawingState, seg: Bool2D) -> MaskRec:
        area = int(seg.sum())
        for rec in state.masks.values():
            if not rec.derived and rec.area == area and np.array_equal(rec.pixels(), seg):
                return rec
        return self._add_derived(state, seg, hidden=True)

    # ------------------------------------------------------------------ merge and subtract

    def _resolve(self, state: DrawingState, ids: list[str]) -> list[MaskRec]:
        out = []
        for mid in ids:
            rec = state.masks.get(mid)
            if rec is None or rec.hidden:
                raise GuiError(404, "unknown_mask", f"There is no mask {mid!r} in this drawing.")
            out.append(rec)
        return out

    def _add_derived(self, state: DrawingState, seg: Bool2D, *, hidden: bool = False) -> MaskRec:
        rec = MaskRec(
            f"d{state.next_derived}",
            int(seg.sum()),
            masklib.to_outline(seg, (state.display.display_width, state.display.display_height)),
            None,
            derived=True,
            hidden=hidden,
            packed=PackedMask.pack(seg),
        )
        state.next_derived += 1
        state.masks[rec.id] = rec
        return rec

    def merge(self, index: int, ids: list[str]) -> dict[str, Any]:
        with self._lock:
            state = self.open(index)
            if len(ids) < 2:
                raise GuiError(422, "need_two_masks", "Need at least two masks to merge.")
            if len(set(ids)) != len(ids):
                raise GuiError(422, "duplicate_ids", "Each mask can only be listed once.")
            recs = self._resolve(state, ids)
            result = masklib.merge([r.pixels() for r in recs])
            return self._finish_op(state, recs, result)

    def subtract(self, index: int, ids: list[str]) -> dict[str, Any]:
        with self._lock:
            state = self.open(index)
            if len(ids) != 2:
                raise GuiError(422, "need_two_masks", "Can only subtract two masks.")
            if ids[0] == ids[1]:
                raise GuiError(422, "duplicate_ids", "Pick two different masks.")
            recs = self._resolve(state, ids)
            result = masklib.subtract(recs[0].pixels(), recs[1].pixels())
            return self._finish_op(state, recs, result)

    def _finish_op(
        self, state: DrawingState, operands: list[MaskRec], seg: Bool2D
    ) -> dict[str, Any]:
        rec = self._add_derived(state, seg)
        for r in operands:
            r.hidden = True
        return _mask_payload(rec)

    # ------------------------------------------------------------------------------- save

    def save(self, index: int, data: SaveData) -> dict[str, Any]:
        with self._lock:
            state = self.open(index)
            if data.true_chs < 0:
                raise GuiError(422, "invalid_request", "True CHs must be 0 or more.")
            if data.no_ch and data.annotations:
                raise GuiError(
                    422,
                    "no_ch_with_annotations",
                    "'No Coronal Holes' can only be saved without any annotations.",
                )
            if not data.no_ch and not data.annotations:
                raise GuiError(
                    422,
                    "nothing_to_save",
                    "Nothing to save: add an annotation or mark the drawing 'No Coronal Holes'.",
                )
            warnings: list[str] = []
            info: list[Annotation] = []
            seen_masks: set[str] = set()
            seen_ids: set[str] = set()
            for n, item in enumerate(data.annotations, 1):
                (rec,) = self._resolve_for_save(state, item.mask_id)
                if item.mask_id in seen_masks:
                    warnings.append(f"Mask {item.mask_id} is saved more than once.")
                seen_masks.add(item.mask_id)
                if not item.id.strip():
                    warnings.append(f"Annotation {n} has an empty id.")
                elif item.id in seen_ids:
                    warnings.append(f"The id {item.id!r} is used more than once.")
                seen_ids.add(item.id)
                info.append(
                    Annotation(
                        mask_region=_region(rec),
                        confidence=item.confidence,
                        id=item.id,
                        flagged=item.flagged,
                        polarity=item.polarity,
                    )
                )
            selection = ToolSelection(
                info=list(info),
                sam_detected=len(info),
                true_chs=data.true_chs,
                all_detected=len(info) == data.true_chs,
                quality="Bad" if data.quality == "Bad" else "Good",
            )
            try:
                npz, js = self.store.save(self.drawings[index], selection, data.elapsed_seconds)
            except DataError as exc:
                raise GuiError(422, "invalid_annotation", str(exc)) from exc
            except OSError as exc:
                raise GuiError(500, "save_failed", f"Could not save: {exc}") from exc
            state.existing_loaded = False
            state.existing = None
            return {"saved": True, "npz": str(npz), "json": str(js), "warnings": warnings}

    def _resolve_for_save(self, state: DrawingState, mask_id: str) -> list[MaskRec]:
        rec = state.masks.get(mask_id)  # consumed (hidden) masks may still be saved by id
        if rec is None:
            raise GuiError(404, "unknown_mask", f"There is no mask {mask_id!r} in this drawing.")
        return [rec]


def _region(rec: MaskRec) -> SamMask | dict[str, Any]:
    seg = rec.pixels()
    if rec.derived:  # merged/subtracted/loaded: only the mask and its area (as the old app did)
        return {"segmentation": seg, "area": np.int32(rec.area)}  # int32 as in the published files
    m = rec.meta
    return SamMask(
        segmentation=seg,
        area=rec.area,
        bbox=tuple(m.get("bbox") or ()),
        predicted_iou=rec.predicted_iou,
        point_coords=m.get("point_coords") or [],
        stability_score=m.get("stability_score"),
        crop_box=tuple(m.get("crop_box") or ()),
    )


def _mask_payload(rec: MaskRec) -> dict[str, Any]:
    return {
        "id": rec.id,
        "area": rec.area,
        "predicted_iou": rec.predicted_iou,
        "derived": rec.derived,
        "bbox": rec.outline.bbox,
        "polygons": rec.outline.polygons,
    }


def static_ready(path: Path | None) -> bool:
    return path is not None and (path / "index.html").is_file()
