"""Which days a training run can use, and the cubes and labels of those days (numpy, no torch).

A day is usable when it has the mask and all eight maps, every map is a preprocessed 512x512 one
and (when read) every file decodes. Days that fail are not an error: they are listed with a reason
so the run can report them (`raw` = a 4096 px map not yet converted, `missing`, `unreadable`).

Input: the `chasm.prep.sdo.to_model_input` cube (clip, asinh, `x*2-1`) at 512 px, from a cached
cube file when `cubes_dir` has one, else from the FITS maps. Label: `SdoDataset.read_label`
(flipped to the maps' orientation). Both are reduced to a stage resolution afterwards, in the
order of the old pipeline (normalize at 512, then block-mean; mask block-mean then `>= 0.1`).

Python 3.12 syntax only (a pod may import this).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from chasm.data.errors import DataError
from chasm.data.npz import load_npy
from chasm.data.sdo import WAVELENGTHS, SdoDataset, read_fits, read_fits_shape
from chasm.prep.sdo import to_model_input

SIZE = 512
REASONS = ("raw", "missing", "unreadable")

Array = npt.NDArray[Any]


@dataclass(frozen=True)
class SkippedDay:
    date: str
    reason: str  # one of REASONS
    detail: str = ""


@dataclass
class DayScan:
    """Result of checking the candidate days."""

    candidates: int = 0
    used: list[str] = field(default_factory=list)
    skipped: list[SkippedDay] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        return {r: sum(1 for s in self.skipped if s.reason == r) for r in REASONS}


def take_spread(days: Sequence[str], n: int | None) -> list[str]:
    """At most `n` days evenly spread over `days` (all of them when `n` is None or large)."""
    if n is None or n >= len(days):
        return list(days)
    if n <= 0:
        return []
    step = (len(days) - 1) / max(n - 1, 1)
    return [days[round(i * step)] for i in range(n)]


def _cached_cube(cubes_dir: Path | None, date: str) -> Path | None:
    if cubes_dir is None:
        return None
    path = cubes_dir / f"{date}.npy"
    return path if path.is_file() else None


def check_day(
    dataset: SdoDataset, date: str, cubes_dir: Path | None = None, *, need_mask: bool = True
) -> SkippedDay | None:
    """None when the day is usable, else why not. Reads FITS headers only.

    `need_mask=False` is for making predictions, which do not read the label.
    """
    if need_mask and not dataset.mask_path(date).is_file():
        return SkippedDay(date, "missing", "mask")
    if _cached_cube(cubes_dir, date) is not None:
        return None
    for wavelength in WAVELENGTHS:
        path = dataset.aia_path(date, wavelength)
        if not path.is_file():
            return SkippedDay(date, "missing", f"{wavelength} map")
        try:
            shape = read_fits_shape(path)
        except DataError as exc:
            return SkippedDay(date, "unreadable", str(exc))
        if shape != (SIZE, SIZE):
            return SkippedDay(date, "raw", f"{wavelength} map is {shape[1]}x{shape[0]}")
    return None


def scan_days(
    dataset: SdoDataset,
    days: Sequence[str],
    *,
    cubes_dir: Path | None = None,
    limit: int | None = None,
) -> DayScan:
    """Split `days` into usable and skipped. With `limit`, stop at that many usable days.

    The candidates are taken evenly spread; skipped ones are replaced from the remaining days
    (also evenly spread) so `limit` days are used whenever enough usable days exist.
    """
    scan = DayScan(candidates=len(days))
    pool = list(days)
    while pool and (limit is None or len(scan.used) < limit):
        need = None if limit is None else limit - len(scan.used)
        batch = take_spread(pool, need)
        chosen = set(batch)
        pool = [d for d in pool if d not in chosen]
        for date in batch:
            problem = check_day(dataset, date, cubes_dir)
            if problem is None:
                scan.used.append(date)
            else:
                scan.skipped.append(problem)
    scan.used.sort()
    return scan


class DayStore:
    """Reads (and optionally caches) the 512 px cube and label of days."""

    def __init__(
        self, dataset: SdoDataset, cubes_dir: str | Path | None = None, cache: bool = True
    ) -> None:
        self.dataset = dataset
        self.cubes_dir = Path(cubes_dir) if cubes_dir else None
        self.cache = cache
        self._cubes: dict[str, npt.NDArray[np.float16]] = {}
        self._labels: dict[str, npt.NDArray[np.bool_]] = {}
        self.cubes_from_cache = 0
        self.cubes_from_fits = 0

    def _read_cube(self, date: str) -> npt.NDArray[np.float16]:
        cached = _cached_cube(self.cubes_dir, date)
        if cached is not None:
            cube = np.asarray(load_npy(cached))
            self.cubes_from_cache += 1
        else:
            maps: dict[int, Array] = {}
            for wavelength in WAVELENGTHS:
                data = read_fits(self.dataset.aia_path(date, wavelength))
                if data.shape != (SIZE, SIZE):
                    raise DataError(f"{date}: {wavelength} map is {data.shape}, not {SIZE}x{SIZE}")
                maps[wavelength] = data
            cube = to_model_input(maps)
            self.cubes_from_fits += 1
        if cube.shape != (len(WAVELENGTHS), SIZE, SIZE):
            raise DataError(f"{date}: cube has shape {cube.shape}")
        if not np.isfinite(cube).all():
            raise DataError(f"{date}: cube has non-finite values")
        return np.asarray(cube, dtype=np.float16)

    def cube(self, date: str) -> npt.NDArray[np.float16]:
        """`(8, 512, 512)` float16 in [-1, 1]."""
        if date in self._cubes:
            return self._cubes[date]
        cube = self._read_cube(date)
        if self.cache:
            self._cubes[date] = cube
        return cube

    def label(self, date: str) -> npt.NDArray[np.bool_]:
        """`(512, 512)` boolean mask in the maps' orientation (flipped, see `SdoDataset`)."""
        if date in self._labels:
            return self._labels[date]
        label = np.ascontiguousarray(self.dataset.read_label(date))
        if label.shape != (SIZE, SIZE):
            raise DataError(f"{date}: mask has shape {label.shape}")
        if self.cache:
            self._labels[date] = label
        return label

    def warm(
        self, days: Sequence[str], on_day: Callable[[str], None] | None = None
    ) -> tuple[list[str], list[SkippedDay]]:
        """Read every day now. Returns `(readable, skipped)`; unreadable days are not cached."""
        good: list[str] = []
        bad: list[SkippedDay] = []
        for date in days:
            try:
                self.cube(date)
                self.label(date)
            except (DataError, OSError, ValueError) as exc:
                self._cubes.pop(date, None)
                bad.append(SkippedDay(date, "unreadable", str(exc)))
            else:
                good.append(date)
            if on_day:
                on_day(date)
        return good, bad


def estimate_memory_bytes(n_days: int, resolution: int, channels: int = 8) -> int:
    """Rough RAM of a run: the 512 px cube cache plus the arrays reduced to `resolution`."""
    full = n_days * (channels * SIZE * SIZE * 2 + SIZE * SIZE)  # float16 cube + bool label
    item = 4 if resolution <= 128 else 2
    reduced = (
        0 if resolution == SIZE else n_days * (channels * resolution**2 * item + resolution**2)
    )
    return full + reduced
