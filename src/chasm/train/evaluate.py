"""Scoring a model (or a folder of its predictions) on the CHASM-SWPC days. numpy only.

A `DaySource` turns a date into a `Day`: the probability map `(512, 512)` in the orientation of
the FITS maps, the label in the same orientation, and the two regions the paper scores, the full
frame and the central band. The probabilities come either from a predictor (a callable that maps
the day's `(8, 512, 512)` input cube to probabilities; the torch one is in `chasm.train.predict`)
or from a folder of saved predictions (`<date>.npy`, as in the published
`chasm_swpc_model_predictions`).

Defaults follow the validation code of the original (`train/metric.py`): no outside-disk zeroing
and all rows of the band. Zeroing is available because the published detector zeroes everything
beyond one solar radius when it builds its maps.

Days that cannot be read (a raw 4096 px map where a preprocessed one is expected, a missing file)
are skipped and reported with their reason; the caller decides whether that is an error.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from chasm.data.errors import DataError
from chasm.data.npz import load_npy
from chasm.data.sdo import WAVELENGTHS, SdoDataset, read_fits
from chasm.prep.sdo import to_model_input
from chasm.train import metrics

log = logging.getLogger(__name__)

Array = npt.NDArray[Any]
Predictor = Callable[[Array], Array]
REGIONS = ("full", "band")
BAND_MODES = ("header", "fixed")
DEFAULT_CANDIDATES = 1000  # percentile candidates of the threshold search (paper appendix)
PAPER_CANDIDATES = 200  # the authors' table script (`determine_thresholds`, max_threshold_count)
SIZE = 512


@dataclass(frozen=True)
class Day:
    date: str
    probs: npt.NDArray[np.float32]
    label: npt.NDArray[np.bool_]
    regions: dict[str, Array | None]  # None = every pixel
    disk: npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Skipped:
    date: str
    reason: str


class DaySource:
    """Loads days for scoring. Exactly one of `predict` and `predictions_dir` is needed."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        predict: Predictor | None = None,
        predictions_dir: str | Path | None = None,
        cubes_dir: str | Path | None = None,
        extra_aia_dirs: Sequence[str | Path] = (),
        band: str = "header",
        zero_outside_disk: bool = False,
    ) -> None:
        if (predict is None) == (predictions_dir is None):
            raise ValueError("give exactly one of predict and predictions_dir")
        if band not in BAND_MODES:
            raise ValueError(f"band must be one of {BAND_MODES}")
        self.dataset = SdoDataset(data_dir, extra_aia_dirs)
        self.predict = predict
        self.predictions_dir = Path(predictions_dir) if predictions_dir else None
        self.cubes_dir = Path(cubes_dir) if cubes_dir else None
        self.band = band
        self.zero_outside_disk = zero_outside_disk
        self.cubes_from_cache = 0
        self.cubes_from_fits = 0

    def cube(self, date: str) -> npt.NDArray[np.float32]:
        """The day's `(8, 512, 512)` model input in [-1, 1]: cached cube if present, else FITS."""
        if self.cubes_dir is not None:
            cached = self.cubes_dir / f"{date}.npy"
            if cached.is_file():
                self.cubes_from_cache += 1
                return np.asarray(load_npy(cached), dtype=np.float32)
        maps: dict[int, Array] = {}
        for wavelength in WAVELENGTHS:
            path = self.dataset.aia_path(date, wavelength)
            if not path.is_file():
                raise DataError(f"missing {path.name} for wavelength {wavelength}")
            data = read_fits(path)
            if data.shape != (SIZE, SIZE):
                raise DataError(
                    f"{wavelength} map is {data.shape[1]}x{data.shape[0]}, not a preprocessed "
                    f"{SIZE}x{SIZE} map (raw file; convert it with `chasm prep sdo --raw`)"
                )
            maps[wavelength] = data
        self.cubes_from_fits += 1
        return to_model_input(maps)

    def probabilities(self, date: str) -> npt.NDArray[np.float32]:
        if self.predictions_dir is not None:
            path = self.predictions_dir / f"{date}.npy"
            if not path.is_file():
                raise DataError(f"no prediction file {path.name} in {self.predictions_dir}")
            probs = np.asarray(load_npy(path), dtype=np.float32)
        else:
            assert self.predict is not None
            probs = np.asarray(self.predict(self.cube(date)), dtype=np.float32)
        if probs.shape != (SIZE, SIZE):
            raise DataError(f"{date}: predictions have shape {probs.shape}, expected {SIZE}x{SIZE}")
        return probs

    def load(self, date: str) -> Day:
        probs = self.probabilities(date)
        label = self.dataset.read_label(date)
        if label.shape != probs.shape:
            raise DataError(f"{date}: mask {label.shape} does not match {probs.shape}")
        scale = self.dataset.solar_scale(date, SIZE)
        disk = metrics.disk_mask(SIZE, scale.rsun_px)
        if self.zero_outside_disk:
            probs = np.where(disk, probs, np.float32(0.0))
        if self.band == "header":
            band = metrics.central_band_mask(SIZE, rsun_obs=scale.rsun_obs, rsun_px=scale.rsun_px)
        else:
            band = metrics.central_band_mask(SIZE)
        return Day(date, probs, label, {"full": None, "band": band}, disk)


# --------------------------------------------------------------------------------- thresholds


def search_thresholds(
    source: DaySource,
    days: Sequence[str],
    *,
    n_candidates: int = DEFAULT_CANDIDATES,
    on_day: Callable[[str], None] | None = None,
) -> tuple[dict[str, metrics.ThresholdResult], list[Skipped]]:
    """The best threshold per region on `days` (the training split), streaming day by day."""
    searches = {name: metrics.ThresholdSearch() for name in REGIONS}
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
        raise DataError("none of the training days could be read; cannot optimize a threshold")
    return {name: s.best(n_candidates) for name, s in searches.items()}, skipped


# ------------------------------------------------------------------------------- comparison


@dataclass
class Comparison:
    """How a model's probabilities differ from saved predictions, over the days compared."""

    threshold: float
    days: int = 0
    max_abs: float = 0.0
    worst_day: str | None = None
    sum_mean_abs: float = 0.0
    agree: int = 0
    pixels: int = 0
    by_day: dict[str, dict[str, float]] = field(default_factory=dict)

    def add(self, date: str, probs: Array, reference: Array) -> None:
        diff = np.abs(probs.astype(np.float64) - reference.astype(np.float64))
        day_max, day_mean = float(diff.max()), float(diff.mean())
        same = int(np.count_nonzero((probs >= self.threshold) == (reference >= self.threshold)))
        self.days += 1
        self.sum_mean_abs += day_mean
        self.agree += same
        self.pixels += diff.size
        if day_max >= self.max_abs:
            self.max_abs, self.worst_day = day_max, date
        self.by_day[date] = {
            "maxAbsDiff": day_max,
            "meanAbsDiff": day_mean,
            "agreement": same / diff.size,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "days": self.days,
            "threshold": self.threshold,
            "maxAbsDiff": self.max_abs,
            "worstDay": self.worst_day,
            "meanAbsDiff": self.sum_mean_abs / self.days if self.days else None,
            "agreement": self.agree / self.pixels if self.pixels else None,
        }


# ------------------------------------------------------------------------------------ scoring


@dataclass
class EvalResult:
    scores: dict[str, dict[float, metrics.Scores]]  # region -> threshold -> scores
    evaluated: list[str]
    skipped: list[Skipped]
    comparison: Comparison | None = None


def score_days(
    source: DaySource,
    days: Sequence[str],
    thresholds: Mapping[str, Sequence[float]],
    *,
    compare_dir: str | Path | None = None,
    compare_threshold: float = 0.5,
    on_day: Callable[[str], None] | None = None,
    on_loaded: Callable[[Day], None] | None = None,
) -> EvalResult:
    """Confusion counts per day for every region and threshold; one pass over `days`.

    `thresholds[region]` lists the thresholds to score that region at. With `compare_dir` the
    probabilities are also compared with `<compare_dir>/<date>.npy` (days lacking one are skipped
    for the comparison only). `on_loaded` sees every day that was read (the per-image table).
    """
    accs = {
        (region, t): metrics.Accumulator() for region, values in thresholds.items() for t in values
    }
    comparison = Comparison(compare_threshold) if compare_dir else None
    reference = DaySource(source.dataset.root, predictions_dir=compare_dir) if compare_dir else None
    evaluated: list[str] = []
    skipped: list[Skipped] = []
    for date in days:
        try:
            day = source.load(date)
        except DataError as exc:
            skipped.append(Skipped(date, str(exc)))
        else:
            evaluated.append(date)
            if on_loaded is not None:
                on_loaded(day)
            for (region, t), acc in accs.items():
                acc.add(date, metrics.confusion(day.probs >= t, day.label, day.regions[region]))
            if comparison is not None and reference is not None:
                try:
                    comparison.add(date, day.probs, reference.probabilities(date))
                except DataError as exc:
                    log.warning("%s: not compared: %s", date, exc)
        if on_day:
            on_day(date)
    scores: dict[str, dict[float, metrics.Scores]] = {}
    for (region, t), acc in accs.items():
        scores.setdefault(region, {})[t] = acc.scores()
    return EvalResult(scores, evaluated, skipped, comparison)
