"""Segmentation metrics, the central band and the train-split threshold search (pure numpy).

Metrics (all from a confusion matrix, so counts can be summed over days):

* accuracy = (TP + TN) / all pixels
* TSS (true skill statistic) = sensitivity + specificity - 1
* IoU = TP / (TP + FP + FN), defined as 1 when prediction and label are both empty

Three ways to combine days are offered and reported side by side, because the paper does not say
which it uses: `Scores.pooled` (counts summed over all days, then one metric), `Scores.per_day`
(the metric of each day, averaged; days where a metric is undefined are left out of that mean)
and `Scores.zero_filled` (the same average, but an undefined sensitivity or IoU counts as 0, as in
the authors' table script `StatisticsHelper.compare_datasets`; `chasm train eval --metrics paper`).

The central band is the strip of columns within [-400", +400"] of disk centre (all rows). The old
code hard-coded columns 160:351 of 512; `central_band_columns` derives them from the day's solar
radius (`RSUN_OBS` in arcsec and `R_SUN` in pixels of the FITS header). Both are provided.

Threshold search (paper Appendix B): candidate thresholds are percentiles of the predicted
probabilities of the training days (at most 1000), and the one that maximises the mean of
accuracy, TSS and IoU wins. `ThresholdSearch` does this without holding all days in memory by
histogramming the probabilities of positive and negative pixels in 100 000 uniform bins of
[0, 1]; a candidate is therefore resolved to 1e-5 in probability, far finer than the grid itself.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[Any]

OLD_BAND = slice(160, 351)  # the columns the original code used at 512 px
BAND_HALF_WIDTH_ARCSEC = 400.0
N_BINS = 100_000


# ---------------------------------------------------------------------------------- confusion


@dataclass(frozen=True)
class Confusion:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __add__(self, other: "Confusion") -> "Confusion":
        return Confusion(
            self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn
        )

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else float("nan")

    @property
    def sensitivity(self) -> float:
        pos = self.tp + self.fn
        return self.tp / pos if pos else float("nan")

    @property
    def specificity(self) -> float:
        neg = self.tn + self.fp
        return self.tn / neg if neg else float("nan")

    @property
    def tss(self) -> float:
        return self.sensitivity + self.specificity - 1.0

    @property
    def iou(self) -> float:
        union = self.tp + self.fp + self.fn
        return self.tp / union if union else 1.0

    @property
    def dice(self) -> float:
        """2 TP / (2 TP + FP + FN); NaN when prediction and label are both empty."""
        denom = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denom if denom else float("nan")

    def as_dict(self) -> dict[str, float]:
        return {"accuracy": self.accuracy, "tss": self.tss, "iou": self.iou, "dice": self.dice}

    def zero_filled(self) -> dict[str, float]:
        """The metrics of the authors' table script: undefined ratios are 0, not NaN.

        Sensitivity is 0 when the label is empty, the false-alarm rate 0 when there is no negative,
        IoU 0 when prediction and label are both empty (note: `iou` above says 1).
        """
        pos, neg, union = self.tp + self.fn, self.tn + self.fp, self.tp + self.fp + self.fn
        pod = self.tp / pos if pos else 0.0
        far = self.fp / neg if neg else 0.0
        return {
            "accuracy": self.accuracy if self.total else 0.0,
            "tss": pod - far,
            "iou": self.tp / union if union else 0.0,
            "dice": 2 * self.tp / (2 * self.tp + self.fp + self.fn) if union else 0.0,
        }


def confusion(pred: Array, label: Array, region: Array | None = None) -> Confusion:
    """Counts for boolean `pred` and `label`, restricted to `region` (all pixels when None)."""
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(label, dtype=bool)
    if p.shape != t.shape:
        raise ValueError(f"prediction {p.shape} and label {t.shape} differ in shape")
    if region is not None:
        r = np.asarray(region, dtype=bool)
        p, t = p[r], t[r]
    tp = int(np.count_nonzero(p & t))
    fp = int(np.count_nonzero(p & ~t))
    fn = int(np.count_nonzero(~p & t))
    return Confusion(tp, fp, fn, p.size - tp - fp - fn)


@dataclass(frozen=True)
class Scores:
    """Metrics over a set of days, combined both ways."""

    days: int
    pooled: dict[str, float]
    per_day: dict[str, float]
    zero_filled: dict[str, float]
    counts: Confusion


@dataclass
class Accumulator:
    """Confusion counts per day, summed over days."""

    by_day: dict[str, Confusion] = field(default_factory=dict)

    def add(self, date: str, counts: Confusion) -> None:
        self.by_day[date] = counts

    def scores(self) -> Scores:
        total = Confusion()
        for c in self.by_day.values():
            total = total + c
        per_day: dict[str, float] = {}
        for key in ("accuracy", "tss", "iou", "dice"):
            values = [c.as_dict()[key] for c in self.by_day.values()]
            finite = [v for v in values if not np.isnan(v)]
            per_day[key] = float(np.mean(finite)) if finite else float("nan")
        zero_filled = {
            key: float(np.mean([c.zero_filled()[key] for c in self.by_day.values()]))
            if self.by_day
            else float("nan")
            for key in ("accuracy", "tss", "iou", "dice")
        }
        return Scores(len(self.by_day), total.as_dict(), per_day, zero_filled, total)


# ------------------------------------------------------------------------------ band and disk


def central_band_columns(
    size: int = 512,
    *,
    rsun_obs: float | None = None,
    rsun_px: float | None = None,
    half_width_arcsec: float = BAND_HALF_WIDTH_ARCSEC,
) -> slice:
    """The columns of the central band as a slice.

    With `rsun_obs` (arcsec) and `rsun_px` (the solar radius in pixels of a `size`-pixel frame)
    the band is every column whose centre lies within `half_width_arcsec` of the frame centre.
    Without them it is the old fixed band `160:351`, scaled to `size`.
    """
    if rsun_obs is None or rsun_px is None:
        scale = size / 512
        return slice(round(OLD_BAND.start * scale), round(OLD_BAND.stop * scale))
    if rsun_obs <= 0 or rsun_px <= 0:
        raise ValueError("rsun_obs and rsun_px must be positive")
    half_px = half_width_arcsec * rsun_px / rsun_obs
    centre = (size - 1) / 2.0
    cols = np.nonzero(np.abs(np.arange(size) - centre) <= half_px)[0]
    if cols.size == 0:
        raise ValueError("the band contains no column")
    return slice(int(cols[0]), int(cols[-1]) + 1)


def central_band_mask(
    size: int = 512, *, rsun_obs: float | None = None, rsun_px: float | None = None
) -> npt.NDArray[np.bool_]:
    """A `(size, size)` boolean mask of the central band (see `central_band_columns`)."""
    mask = np.zeros((size, size), dtype=bool)
    mask[:, central_band_columns(size, rsun_obs=rsun_obs, rsun_px=rsun_px)] = True
    return mask


def disk_mask(size: int, rsun_px: float) -> npt.NDArray[np.bool_]:
    """Pixels whose centre lies within `rsun_px` of the frame centre (the solar disk)."""
    centre = (size - 1) / 2.0
    y, x = np.ogrid[:size, :size]
    return np.asarray((x - centre) ** 2 + (y - centre) ** 2 <= rsun_px**2)


# --------------------------------------------------------------------------- threshold search


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    score: float  # mean of accuracy, TSS and IoU at the threshold
    accuracy: float
    tss: float
    iou: float
    candidates: int


class ThresholdSearch:
    """Streaming search for the threshold that maximises mean(accuracy, TSS, IoU).

    Feed it day by day with `add`, then call `best`. A pixel is positive when `prob >= t`.
    """

    def __init__(self, n_bins: int = N_BINS) -> None:
        self.n_bins = n_bins
        self._pos = np.zeros(n_bins, dtype=np.int64)
        self._neg = np.zeros(n_bins, dtype=np.int64)

    def add(self, probs: Array, labels: Array, region: Array | None = None) -> None:
        p = np.asarray(probs, dtype=np.float64)
        t = np.asarray(labels, dtype=bool)
        if p.shape != t.shape:
            raise ValueError(f"probabilities {p.shape} and labels {t.shape} differ in shape")
        if region is not None:
            r = np.asarray(region, dtype=bool)
            p, t = p[r], t[r]
        if p.size and (np.nanmin(p) < 0.0 or np.nanmax(p) > 1.0):
            raise ValueError("probabilities must lie in [0, 1]")
        bins = np.minimum((p * self.n_bins).astype(np.int64), self.n_bins - 1)
        self._pos += np.bincount(bins[t], minlength=self.n_bins)
        self._neg += np.bincount(bins[~t], minlength=self.n_bins)

    def best(self, n_candidates: int = 1000) -> ThresholdResult:
        total = self._pos + self._neg
        n = int(total.sum())
        if n == 0 or n_candidates < 1:
            raise ValueError("no pixels to search, or no candidates requested")
        cum = np.cumsum(total)
        # candidate i is the value at the i-th percentile: the first bin holding that rank
        ranks = np.linspace(0.0, 1.0, n_candidates) * (n - 1)
        starts = np.unique(np.searchsorted(cum, ranks, side="right"))
        starts = starts[starts < self.n_bins]
        # tp(k): positives in bins >= k, and likewise for the negatives
        pos_ge = np.concatenate([np.cumsum(self._pos[::-1])[::-1], [0]])
        neg_ge = np.concatenate([np.cumsum(self._neg[::-1])[::-1], [0]])
        n_pos, n_neg = int(self._pos.sum()), int(self._neg.sum())
        tp = pos_ge[starts].astype(np.float64)
        fp = neg_ge[starts].astype(np.float64)
        fn = n_pos - tp
        tn = n_neg - fp
        acc = (tp + tn) / n
        with np.errstate(divide="ignore", invalid="ignore"):
            tss = tp / n_pos + tn / n_neg - 1.0 if n_pos and n_neg else np.full_like(tp, np.nan)
            iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), 1.0)
        score = (acc + tss + iou) / 3.0
        if np.all(np.isnan(score)):
            raise ValueError("cannot score thresholds: labels have a single class")
        i = int(np.nanargmax(score))
        return ThresholdResult(
            threshold=float(starts[i]) / self.n_bins,
            score=float(score[i]),
            accuracy=float(acc[i]),
            tss=float(tss[i]),
            iou=float(iou[i]),
            candidates=int(starts.size),
        )


def optimize_threshold(
    probs: Array | Sequence[Array],
    labels: Array | Sequence[Array],
    n_candidates: int = 1000,
    region: Array | None = None,
) -> ThresholdResult:
    """Best threshold for one array pair, or for several (a list of days) without stacking them."""
    search = ThresholdSearch()
    if isinstance(probs, np.ndarray):
        search.add(probs, np.asarray(labels), region)
    else:
        for p, t in zip(probs, labels, strict=True):
            search.add(p, t, region)
    return search.best(n_candidates)
