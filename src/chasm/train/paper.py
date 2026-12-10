"""The authors' evaluation, reproduced: per-metric threshold search and the per-image tables.

Source: `experiment2/threshold_search.py` (search), `generate_csv_from_npy_folders.py` (one row of
metrics per image), `create_table.py` (mean over the November-December rows) and
`csv_to_latex_table.py` (the small LaTeX table). numpy and the standard library only.

Threshold search (`PaperSearch`): counts are pooled over all searched days (full frame, or the
central band). The candidate thresholds are `np.percentile` of the pooled model outputs that are
at least `floor`: `n` of them, evenly spaced in percent, de-duplicated, with the floor added when
the lowest is above it. The script's default floor is 0.5, but the runs behind the published
result files used 0.0 (their TSS optimum is 0.001). A pixel is positive when
`prob >= threshold`. The best threshold is picked per metric (TSS = POD - FAR, accuracy, IoU,
Dice; undefined ratios are 0; the first maximum wins, so the lowest threshold among ties).
Because every candidate is at least `floor`, only pixels with `prob >= floor` need to be kept,
which makes the search exact (no binning) and, for the default floor, cheap in memory.

Per-image rows use a strict `prob > threshold`, as the authors' table script does.
"""

import csv
import io
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from chasm.data.errors import DataError
from chasm.train import metrics
from chasm.train.evaluate import Day, DaySource, Skipped

Array = npt.NDArray[Any]

METRICS = ("tss", "accuracy", "iou", "dice")
FLOOR = 0.5  # the authors only consider thresholds >= 0.5
PAPER_BAND = metrics.OLD_BAND  # columns 160:351, `filter_mask[:, 160:351]`
SUMMARY_MONTHS = (11, 12)  # create_table.py keeps the November-December rows
IMAGE_METRICS = ("accuracy", "tss", "iou", "dice", "pod", "far")


# ---------------------------------------------------------------------------- threshold search


@dataclass(frozen=True)
class MetricBest:
    """The best candidate for one metric, with the pooled counts at that threshold."""

    threshold: float
    score: float
    tp: int
    fp: int
    fn: int
    tn: int


@dataclass(frozen=True)
class PaperResult:
    candidates: int  # thresholds actually tried
    best: dict[str, MetricBest]


def _percentiles(sorted_values: Array, count: int) -> Array:
    """`np.percentile(values, np.linspace(0, 100, count))` on an already sorted array (linear
    interpolation, as numpy's default), without the copy numpy makes."""
    pos = np.linspace(0, 100, count) / 100.0 * (sorted_values.size - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, sorted_values.size - 1)
    frac = pos - lo
    low = sorted_values[lo].astype(np.float64)
    return np.asarray(low + (sorted_values[hi].astype(np.float64) - low) * frac)


def candidate_thresholds(values: Array, n_candidates: int, floor: float = FLOOR) -> Array:
    """The authors' candidates from the pooled outputs `values` that are `>= floor`."""
    kept = np.sort(np.asarray(values)[np.asarray(values) >= floor])
    return _candidates_from_sorted(kept, n_candidates, floor)


def _candidates_from_sorted(kept: Array, n_candidates: int, floor: float) -> Array:
    if kept.size == 0:
        return np.array([floor])
    unique = int(np.count_nonzero(np.diff(kept))) + 1
    n = min(n_candidates, unique)
    if n <= 1:
        return np.array([floor])
    cands = np.unique(_percentiles(kept, n))
    if cands[0] > floor:
        cands = np.insert(cands, 0, floor)
    return cands


def _scores(tp: Array, fp: Array, fn: Array, tn: Array) -> dict[str, Array]:
    """The four metrics for arrays of counts; an undefined ratio is 0."""

    def ratio(a: Array, b: Array) -> Array:
        return np.divide(a, b, out=np.zeros(a.shape), where=b > 0)

    total = tp + fp + fn + tn
    return {
        "tss": ratio(tp, tp + fn) - ratio(fp, fp + tn),
        "accuracy": ratio(tp + tn, total),
        "iou": ratio(tp, tp + fp + fn),
        "dice": ratio(2 * tp, 2 * tp + fp + fn),
    }


class PaperSearch:
    """Feed it day by day with `add`, then `best(n_candidates)`.

    Only pixels with `prob >= floor` are kept (every candidate is at least `floor`, so the rest
    is always predicted negative and only needs counting). With `floor=0` that is every pixel:
    about 5 bytes per pixel, plus a sorted copy while searching.
    """

    def __init__(self, floor: float = FLOOR) -> None:
        self.floor = floor
        self._pos: list[Array] = []
        self._neg: list[Array] = []
        self._pos_below = 0
        self._neg_below = 0

    def add(self, probs: Array, labels: Array, region: Array | None = None) -> None:
        p = np.asarray(probs, dtype=np.float32)
        t = np.asarray(labels, dtype=bool)
        if p.shape != t.shape:
            raise ValueError(f"probabilities {p.shape} and labels {t.shape} differ in shape")
        if region is not None:
            r = np.asarray(region, dtype=bool)
            p, t = p[r], t[r]
        high = p >= self.floor
        self._pos.append(p[high & t])
        self._neg.append(p[high & ~t])
        self._pos_below += int(np.count_nonzero(t & ~high))
        self._neg_below += int(np.count_nonzero(~t & ~high))

    def best(self, n_candidates: int = 200) -> PaperResult:
        if n_candidates < 1:
            raise ValueError("n_candidates must be at least 1")
        pos = np.concatenate(self._pos) if self._pos else np.empty(0, dtype=np.float32)
        neg = np.concatenate(self._neg) if self._neg else np.empty(0, dtype=np.float32)
        self._pos, self._neg = [], []
        if pos.size + neg.size + self._pos_below + self._neg_below == 0:
            raise ValueError("no pixels to search")
        merged = np.concatenate([pos, neg])
        merged.sort()
        cands = _candidates_from_sorted(merged, n_candidates, self.floor)
        del merged
        pos.sort()
        neg.sort()
        n_pos = pos.size + self._pos_below
        n_neg = neg.size + self._neg_below
        # a pixel is positive when prob >= candidate
        tp = (pos.size - np.searchsorted(pos, cands, side="left")).astype(np.float64)
        fp = (neg.size - np.searchsorted(neg, cands, side="left")).astype(np.float64)
        fn = n_pos - tp
        tn = n_neg - fp
        scores = _scores(tp, fp, fn, tn)
        best: dict[str, MetricBest] = {}
        for name in METRICS:
            i = int(np.argmax(scores[name]))  # first maximum: the lowest threshold of a tie
            best[name] = MetricBest(
                float(cands[i]),
                float(scores[name][i]),
                int(tp[i]),
                int(fp[i]),
                int(fn[i]),
                int(tn[i]),
            )
        return PaperResult(int(cands.size), best)


def search_days(
    source: DaySource,
    days: Sequence[str],
    *,
    n_candidates: int = 200,
    floor: float = FLOOR,
    regions: Iterable[str] = ("full", "band"),
    on_day: Callable[[str], None] | None = None,
) -> tuple[dict[str, PaperResult], list[Skipped]]:
    """The per-metric best thresholds on `days`, per region, streaming day by day."""
    searches = {name: PaperSearch(floor) for name in regions}
    skipped: list[Skipped] = []
    for date in days:
        try:
            day = source.load(date)
        except DataError as exc:
            skipped.append(Skipped(date, str(exc)))
        else:
            for name, search in searches.items():
                search.add(day.probs, day.label, day.regions[name])
        if on_day:
            on_day(date)
    if len(skipped) == len(days):
        raise DataError("none of the days to search could be read; cannot search a threshold")
    return {name: s.best(n_candidates) for name, s in searches.items()}, skipped


def days_in_months(days: Iterable[str], months: Iterable[int]) -> list[str]:
    wanted = set(months)
    return [d for d in days if int(d[5:7]) in wanted]


def parse_months(text: str) -> tuple[int, ...]:
    """`"11,12"` -> (11, 12). Raises `ValueError` for anything that is not months 1-12."""
    try:
        months = tuple(sorted({int(p) for p in text.replace(" ", "").split(",") if p}))
    except ValueError:
        months = ()
    if not months or not all(1 <= m <= 12 for m in months):
        raise ValueError(f"months must be numbers from 1 to 12, like 11,12 (got {text!r})")
    return months


# ------------------------------------------------------------------------------ per-image rows


def _row_metrics(c: metrics.Confusion) -> dict[str, float]:
    """The authors' per-image metrics: undefined ratios are 0, Dice is undefined (NaN)."""
    pos, neg = c.tp + c.fn, c.tn + c.fp
    pod = c.tp / pos if pos else 0.0
    far = c.fp / neg if neg else 0.0
    zero = c.zero_filled()
    return {
        "accuracy": zero["accuracy"],
        "tss": pod - far,
        "iou": zero["iou"],
        "dice": c.dice,
        "pod": pod,
        "far": far,
    }


def region_columns(region: str) -> list[str]:
    return [f"{region}_{m}" for m in IMAGE_METRICS] + [
        f"{region}_{k}" for k in ("tp", "fp", "fn", "tn")
    ]


CSV_COLUMNS = ["date", *region_columns("full"), *region_columns("band")]


@dataclass
class ImageTable:
    """One row per scored day: the metrics of `probs > threshold`, full frame and band."""

    threshold: float
    band_mask: Array | None = None  # None: the day's own band
    rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, day: Day) -> None:
        pred = day.probs > self.threshold
        band = self.band_mask if self.band_mask is not None else day.regions["band"]
        row: dict[str, Any] = {"date": day.date}
        for region, mask in (("full", None), ("band", band)):
            c = metrics.confusion(pred, day.label, mask)
            for name, value in _row_metrics(c).items():
                row[f"{region}_{name}"] = value
            for name in ("tp", "fp", "fn", "tn"):
                row[f"{region}_{name}"] = getattr(c, name)
        self.rows.append(row)


def fixed_band_mask(size: int = 512) -> Array:
    """The authors' band: columns 160:351 of every row."""
    return metrics.central_band_mask(size)


def _cell(value: Any) -> Any:
    if isinstance(value, float):
        return "" if math.isnan(value) else repr(value)
    return value


def _replace(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        tmp.write_text(text, encoding="utf-8", newline="")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """The per-image CSV (header, then one line per day, sorted by date; atomic)."""
    lines: list[list[Any]] = [CSV_COLUMNS]
    lines += [[_cell(row[c]) for c in CSV_COLUMNS] for row in sorted(rows, key=lambda r: r["date"])]
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(lines)
    _replace(path, buf.getvalue())


def summarize(
    rows: Sequence[dict[str, Any]], months: Iterable[int] = SUMMARY_MONTHS
) -> tuple[int, dict[str, dict[str, float]]]:
    """`(days, {region: {metric: mean}})` over the rows of `months`, as `create_table.py`.

    pandas' mean skips undefined (NaN) values, so a day with an undefined Dice is left out of
    the Dice mean only.
    """
    wanted = set(months)
    chosen = [r for r in rows if int(r["date"][5:7]) in wanted]
    out: dict[str, dict[str, float]] = {}
    for region in ("full", "band"):
        means: dict[str, float] = {}
        for name in ("iou", "accuracy", "dice", "tss"):
            values = [r[f"{region}_{name}"] for r in chosen]
            finite = [v for v in values if not math.isnan(v)]
            means[name] = sum(finite) / len(finite) if finite else float("nan")
        out[region] = means
    return len(chosen), out


SUMMARY_HEADER = ["Model", "Mean IoU", "Mean Accuracy", "Mean Dice Score", "Mean TSS"]


def _summary_table(label: str, summary: dict[str, dict[str, float]]) -> list[list[str]]:
    """Rows of the authors' summary table (values rounded to 3 decimals)."""
    table = []
    for region, suffix in (("full", ""), ("band", " (Central Band)")):
        m = summary[region]
        table.append(
            [label + suffix] + [str(round(m[k], 3)) for k in ("iou", "accuracy", "dice", "tss")]
        )
    return table


def write_summary_csv(path: Path, label: str, summary: dict[str, dict[str, float]]) -> None:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(
        [SUMMARY_HEADER, *_summary_table(label, summary)]
    )
    _replace(path, buf.getvalue())


def _tex(text: str) -> str:
    for ch in ("\\", "&", "%", "#", "_"):
        text = text.replace(ch, "\\textbackslash{}" if ch == "\\" else "\\" + ch)
    return text


def write_latex(path: Path, label: str, summary: dict[str, dict[str, float]]) -> None:
    """The small summary table in the layout of `csv_to_latex_table.py` (tabulate `latex_raw`).

    The authors bold the best value of each column across models; with one model there is
    nothing to compare, so nothing is bolded.
    """
    rows = _summary_table(_tex(label), summary)
    width = [max(len(r[i]) for r in [SUMMARY_HEADER, *rows]) for i in range(5)]

    def line(cells: Sequence[str]) -> str:
        return " " + " & ".join(c.ljust(w) for c, w in zip(cells, width, strict=True)) + " \\\\"

    text = "\n".join(
        [
            "\\begin{tabular}{lllll}",
            "\\hline",
            line(SUMMARY_HEADER),
            "\\hline",
            *(line(r) for r in rows),
            "\\hline",
            "\\end{tabular}",
        ]
    )
    _replace(path, text + "\n")
