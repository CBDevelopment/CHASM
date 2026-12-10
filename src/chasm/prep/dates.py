"""Derive the CHASM-SWPC date lists (1407, 1112, 971) from the annotations and the SDO files.

The three lists are nested, each one a filter of the previous:

    tool-annotated days (one DATA-*.npz per day)
      - days missing any of the 8 SDO maps                 -> 1407
      - days the annotators rejected (whole day)           -> 1112
      - days whose AIA maps were not taken together        -> 971

Rules, read from the authors' scripts (`docs/training-data-findings.md` section 9):

* Missing: one of AIA 94/131/171/193/211/304/335 or HMI 6173 has no FITS file. A raw 4096 px map
  still counts as present.
* Rejected: `Quality == "Bad"` (the annotator flagged a region) or SAM found a different number of
  holes than the annotator counted (`SAM Detected != True CHs`, in either direction). A flag
  removes the whole day. The authors' first pass used the stored `All Detected` flag instead
  (`flag` rule); it is wrong on 2017-01-24, whose counts match (6 and 6) but whose flag is False.
* Time shift: the first download matched each map to the drawing time, and maps it could not find
  were fetched again an hour later. Those days have an AIA map about 59.9 minutes away from the
  others (one day 14.9 min), whereas on every other day the seven AIA maps agree to 13 s. A day is
  shifted when its seven AIA maps (header `DATE-OBS`) spread over more than `max_spread` seconds
  (default 60). HMI is not used: its magnetograms come from a different series and differ from AIA
  by minutes to hours on ordinary days. Three days of the shipped 971 list (2019-02-17,
  2022-01-25, 2024-11-27) cannot be reproduced this way; the findings doc explains why.

No domain function here prints or touches the network; `data_dir` is only read.
"""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Literal

from chasm.data.dates import DATASETS, dates_file, read_dates, year_of
from chasm.data.errors import DataError
from chasm.data.fitsheader import read_observation_time
from chasm.data.sdo import WAVELENGTHS, SdoDataset
from chasm.data.selections import SelectionSummary, read_selection_summary
from chasm.data.swpc import ToolSelectionStore
from chasm.prep.errors import PrepError

log = logging.getLogger(__name__)

Rule = Literal["counts", "flag"]
DEFAULT_MAX_SPREAD = (
    60.0  # seconds; unshifted AIA maps agree to 13 s, shifted days are 15 to 60 min off
)
HMI = 6173
LIST_ORDER = ("1407", "1112", "971")
Progress = Callable[[str, int, int], None]


@dataclass(frozen=True)
class Day:
    """Everything learned about one annotated day."""

    date: str
    missing: tuple[int, ...] = ()  # wavelengths without a FITS file
    summary: SelectionSummary | None = None
    aia_spread: float | None = None  # seconds between the earliest and latest AIA map
    hmi_offset: float | None = None  # HMI minus the median AIA time, seconds (information only)
    rejected: str | None = None  # why the annotators' selection removes the day
    error: str | None = None  # something that stopped the day from being classified


@dataclass
class Survey:
    """The three derived lists plus the evidence behind every removal."""

    rule: Rule
    max_spread: float
    days: dict[str, Day] = field(default_factory=dict)
    lists: dict[str, list[str]] = field(default_factory=dict)

    @property
    def annotated(self) -> list[str]:
        return sorted(self.days)

    @property
    def problems(self) -> dict[str, str]:
        return {d: day.error for d, day in sorted(self.days.items()) if day.error}

    def quirks(self) -> list[str]:
        """Days whose stored `All Detected` flag disagrees with their detection counts."""
        return [d for d, day in sorted(self.days.items()) if day.summary and day.summary.flag_quirk]


@dataclass(frozen=True)
class YearRow:
    year: str  # "2017" ... or "all"
    annotated: int
    missing_wavelength: int
    d1407: int
    removed_quality: int
    d1112: int
    removed_shift: int
    d971: int


@dataclass(frozen=True)
class Comparison:
    """A derived list against the file shipped in the data folder."""

    name: str
    derived: int
    shipped: int | None  # None: no such file
    only_derived: tuple[str, ...] = ()
    only_shipped: tuple[str, ...] = ()
    why: Mapping[str, str] = field(default_factory=dict)

    @property
    def identical(self) -> bool | None:
        return None if self.shipped is None else not (self.only_derived or self.only_shipped)


def _rejection(summary: SelectionSummary, rule: Rule) -> str | None:
    if summary.quality == "Bad":
        return "Quality is Bad (a region was flagged)"
    if rule == "flag":
        return None if summary.all_detected else "All Detected flag is False"
    if not summary.counts_match:
        return f"SAM detected {summary.sam_detected} of {summary.true_chs} holes"
    return None


def _times(dataset: SdoDataset, date: str) -> tuple[float, float]:
    """`(AIA spread, HMI offset from the median AIA time)` in seconds. Raises `DataError`."""
    aia = sorted(read_observation_time(dataset.aia_path(date, w)) for w in WAVELENGTHS if w != HMI)
    hmi = read_observation_time(dataset.aia_path(date, HMI))
    return (aia[-1] - aia[0]).total_seconds(), (hmi - _median(aia)).total_seconds()


def _median(times: list[datetime]) -> datetime:
    return times[len(times) // 2]


def survey(
    data_dir: str | Path,
    selections_dir: str | Path | None = None,
    *,
    rule: Rule = "counts",
    max_spread: float = DEFAULT_MAX_SPREAD,
    on_progress: Progress | None = None,
) -> Survey:
    """Classify every annotated day and build the three lists. Reads `data_dir`, never writes.

    A day whose selection or FITS headers cannot be read is left out of the list that needs them
    and recorded in `Survey.problems`; it never aborts the survey. Raises `PrepError` when there
    are no tool selections.
    """
    data = Path(data_dir)
    root = Path(selections_dir) if selections_dir is not None else data / "tool_selections"
    files = ToolSelectionStore(root).files()
    if not files:
        raise PrepError(f"No tool selections (DATA-*.npz) under {root}")
    dataset = SdoDataset(data)
    result = Survey(rule, max_spread)
    notify = on_progress or (lambda _phase, _done, _total: None)

    for i, (date, path) in enumerate(sorted(files.items()), start=1):
        missing = tuple(w for w in WAVELENGTHS if not dataset.aia_path(date, w).is_file())
        summary: SelectionSummary | None = None
        error: str | None = None
        try:
            summary = read_selection_summary(path)
        except DataError as exc:
            error = f"tool selection: {exc}"
        rejected = _rejection(summary, rule) if summary else None
        result.days[date] = Day(date, missing, summary, rejected=rejected, error=error)
        notify("selections", i, len(files))

    complete = [d for d, day in result.days.items() if not day.missing]
    keep = [d for d in complete if _usable(result.days[d])]
    for i, date in enumerate(sorted(keep), start=1):
        day = result.days[date]
        try:
            spread, hmi = _times(dataset, date)
        except DataError as exc:
            result.days[date] = replace(day, error=f"FITS header: {exc}")
        else:
            result.days[date] = replace(day, aia_spread=spread, hmi_offset=hmi)
        notify("headers", i, len(keep))

    d1112 = sorted(keep)
    d971 = [
        d for d in d1112 if (gap := result.days[d].aia_spread) is not None and gap <= max_spread
    ]
    result.lists = {"1407": sorted(complete), "1112": d1112, "971": d971}
    return result


def _usable(day: Day) -> bool:
    """Complete day whose selection was read and was not rejected."""
    return day.summary is not None and day.rejected is None


def funnel(result: Survey) -> list[YearRow]:
    """Per-year and total counts of each step (the last row is the total, year `all`)."""
    rows: list[YearRow] = []
    years = sorted({year_of(d) for d in result.days})
    for label, year in [*((str(y), y) for y in years), ("all", None)]:

        def count(days: list[str], y: int | None = year) -> int:
            return sum(1 for d in days if y is None or year_of(d) == y)

        annotated = count(result.annotated)
        n1407, n1112, n971 = (count(result.lists[k]) for k in LIST_ORDER)
        rows.append(
            YearRow(label, annotated, annotated - n1407, n1407, n1407 - n1112, n1112,
                    n1112 - n971, n971)
        )  # fmt: skip
    return rows


def explain(result: Survey, name: str, date: str) -> str:
    """One line on why `date` is (not) in the derived list `name`, for a difference report."""
    day = result.days.get(date)
    if day is None:
        return "no tool selection for this day"
    if name == "1407":
        if day.missing:
            return "missing maps: " + ", ".join(str(w) for w in day.missing)
        return "all 8 maps present here"
    if date not in result.lists["1407"]:
        return "not in the derived 1407 list (missing maps)"
    if name == "1112":
        s = day.summary
        if s is None:
            return day.error or "selection unreadable"
        detail = (
            f"quality {s.quality}, SAM {s.sam_detected} of {s.true_chs}, "
            f"stored All Detected {s.all_detected}"
        )
        return f"{day.rejected} ({detail})" if day.rejected else f"kept ({detail})"
    if date not in result.lists["1112"]:
        return "not in the derived 1112 list"
    if day.aia_spread is None:
        return day.error or "no header times"
    hmi = "" if day.hmi_offset is None else f", HMI {day.hmi_offset / 60:+.1f} min from AIA"
    verdict = "shifted" if day.aia_spread > result.max_spread else "together"
    return f"AIA maps {verdict}: spread {day.aia_spread / 60:.2f} min{hmi}"


def compare(result: Survey, data_dir: str | Path) -> list[Comparison]:
    """Each derived list against `data_dir/chasm_swpc_<n>_dates.txt` (when that file exists)."""
    out: list[Comparison] = []
    for name in LIST_ORDER:
        derived = result.lists[name]
        path = dates_file(data_dir, name)
        if not path.is_file():
            out.append(Comparison(name, len(derived), None))
            continue
        try:
            shipped = read_dates(path)
        except DataError as exc:
            raise PrepError(str(exc)) from exc
        only_derived = sorted(set(derived) - set(shipped))
        only_shipped = sorted(set(shipped) - set(derived))
        why = {d: explain(result, name, d) for d in [*only_derived, *only_shipped]}
        out.append(
            Comparison(
                name, len(derived), len(shipped), tuple(only_derived), tuple(only_shipped), why
            )
        )
    return out


def list_path(out: str | Path, name: str) -> Path:
    """Where `write_lists` puts a list: `<out>/chasm_swpc_<name>_dates.txt`."""
    if name not in DATASETS:
        raise PrepError(f"Unknown list {name!r}")
    return dates_file(out, name)


def write_lists(result: Survey, out: str | Path) -> dict[str, Path]:
    """Write the three lists (one date per line), each atomically. Returns name -> path."""
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name in LIST_ORDER:
        path = list_path(folder, name)
        tmp = path.with_name(path.name + ".part")
        try:
            tmp.write_text("".join(f"{d}\n" for d in result.lists[name]), encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        written[name] = path
    return written
