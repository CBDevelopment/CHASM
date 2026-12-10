"""The small summary fields of a tool-selection file, read without its masks.

A `DATA-*.npz` holds the annotated regions (large) plus four scalars: `Quality` (`Bad` when the
annotator flagged at least one region), `SAM Detected`, `True CHs` and `All Detected`. Day-level
filters only need the scalars, so the `info` member is never decoded.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from chasm.data.errors import DataError
from chasm.data.npz import iter_npz

_MEMBERS = frozenset({"Quality", "SAM Detected", "True CHs", "Label Count", "All Detected"})


@dataclass(frozen=True)
class SelectionSummary:
    quality: str  # "Good" or "Bad"
    sam_detected: int
    true_chs: int
    all_detected: bool  # the flag as stored (see `counts_match`)

    @property
    def counts_match(self) -> bool:
        """SAM found exactly as many holes as the annotator counted."""
        return self.sam_detected == self.true_chs

    @property
    def flag_quirk(self) -> bool:
        """The stored `All Detected` flag disagrees with the counts it should summarize."""
        return self.all_detected != self.counts_match


def _scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.ndarray) and value.size == 1 else value


def read_selection_summary(path: str | Path) -> SelectionSummary:
    """Quality and detection counts of one tool-selection file. Raises `DataError`.

    Older files call `SAM Detected` `Label Count`; a missing `All Detected` is read as the
    counts matching.
    """
    members = {k: _scalar(v) for k, v in iter_npz(path, only=_MEMBERS)}
    detected = members.get("SAM Detected", members.get("Label Count"))
    if detected is None or "True CHs" not in members:
        raise DataError(f"{Path(path).name}: no 'SAM Detected' / 'True CHs'")
    try:
        sam, true = int(detected), int(members["True CHs"])
        flag = bool(members.get("All Detected", sam == true))
    except (TypeError, ValueError) as exc:
        raise DataError(f"{Path(path).name}: unreadable detection counts") from exc
    return SelectionSummary(
        "Bad" if str(members.get("Quality", "Good")) == "Bad" else "Good", sam, true, flag
    )
