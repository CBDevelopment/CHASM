"""Finding mask files and reading/writing annotations for the GUI.

Thin layer over `chasm.data.swpc`: adds the same-time tie rule for mask files, recognising
annotations written by the old app, and the selection time kept in the JSON copy.
"""

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chasm.data.errors import DataError
from chasm.data.names import SAM_MASK_SUFFIXES, drawing_time, extract_date
from chasm.data.swpc import (
    Drawing,
    ToolSelection,
    ToolSelectionStore,
    read_tool_selection,
)

log = logging.getLogger(__name__)


def legacy_name(drawing_name: str) -> str:
    """The file name the old app wrote: `<basename.split('.')[0][:-4]>.npz`."""
    return Path(drawing_name).name.split(".")[0][:-4] + ".npz"


# ------------------------------------------------------------------------------ mask files


class MaskFiles:
    """Date -> SAM mask file(s) under a folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._by_date: dict[str, list[Path]] = {}
        self.refresh()

    def refresh(self) -> None:
        found: dict[str, list[Path]] = {}
        if self.root.is_dir():
            for p in sorted(self.root.rglob("*"), key=lambda q: q.name):
                date = extract_date(p.name)
                if p.is_file() and p.name.endswith(SAM_MASK_SUFFIXES) and date:
                    found.setdefault(date, []).append(p)
        self._by_date = found

    def find(self, drawing: Drawing) -> tuple[Path | None, list[str]]:
        """The mask file for a drawing (matched by date on the file name only) and warnings.

        With several files for one date the one with the same HH-MM is preferred, else the
        first by name, with a warning.
        """
        date = extract_date(drawing.name)
        candidates = self._by_date.get(date, []) if date else []
        if not candidates:
            return None, []
        if len(candidates) == 1:
            return candidates[0], []
        when = drawing_time(drawing.name)
        if when is not None:
            for hhmm in (f"{when:%H-%M}", f"{when:%H%M}"):
                same = [c for c in candidates if hhmm in c.name]
                if same:
                    return same[0], []
        names = ", ".join(c.name for c in candidates)
        return candidates[0], [
            f"Several mask files match {drawing.name} ({names}); using {candidates[0].name}."
        ]


# ------------------------------------------------------------------------------ annotations


@dataclass(frozen=True)
class Saved:
    selection: ToolSelection
    elapsed_seconds: float
    path: Path


class AnnotationStore:
    """Annotations under `root/<year>/DATA-<stem>.npz` (+ `.json`), and legacy files."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._sel = ToolSelectionStore(root)
        self._legacy: dict[str, Path] = {}
        self.refresh()

    def refresh(self) -> None:
        self._sel.refresh()
        self._legacy = {}
        if self.root.is_dir():
            for p in self.root.rglob("*.npz"):
                if not p.name.startswith("DATA-"):
                    self._legacy.setdefault(p.name, p)

    def find(self, drawing: Drawing) -> Path | None:
        return self._sel.find(drawing) or self._legacy.get(legacy_name(drawing.name))

    def is_done(self, drawing: Drawing) -> bool:
        return self.find(drawing) is not None

    def count_done(self, drawings: list[Drawing]) -> int:
        return sum(1 for d in drawings if self.is_done(d))

    def load(self, drawing: Drawing) -> Saved | None:
        path = self.find(drawing)
        if path is None:
            return None
        try:
            selection = read_tool_selection(path)
        except DataError as exc:
            log.warning("Cannot read annotation %s: %s", path, exc)
            return None
        return Saved(selection, _read_elapsed(path), path)

    def save(
        self, drawing: Drawing, selection: ToolSelection, add_seconds: float
    ) -> tuple[Path, Path]:
        """Write the npz and JSON copy. Selection time accumulates across saves in the JSON."""
        previous = self.load(drawing)
        total = (previous.elapsed_seconds if previous else 0.0) + max(add_seconds, 0.0)
        npz = self._sel.save(drawing, selection)
        js = npz.with_suffix(".json")
        doc = json.loads(js.read_text(encoding="utf-8"))
        doc["elapsed_seconds"] = round(total, 3)
        doc["selected_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        _atomic_write(js, json.dumps(doc))
        self.refresh()
        return npz, js


def _read_elapsed(npz: Path) -> float:
    js = npz.with_suffix(".json")
    if not js.is_file():
        return 0.0
    try:
        value: Any = json.loads(js.read_text(encoding="utf-8")).get("elapsed_seconds", 0.0)
        return float(value)
    except (OSError, ValueError, TypeError, AttributeError):
        return 0.0


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".part")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
