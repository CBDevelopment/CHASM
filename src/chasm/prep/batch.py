"""Planning and running the batch conversions behind `chasm prep` (no printing, no typer).

Both batches follow the `sam process-swpc` pattern: `plan_*` splits the work into todo and
already-done, `run_*` yields one `Result` per item, a failure on one item never stops the rest.
"""

import logging
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from chasm.data.dates import year_of
from chasm.data.errors import DataError
from chasm.data.npz import save_npy
from chasm.data.sdo import WAVELENGTHS, SdoDataset, read_fits
from chasm.data.swpc import DrawingsDataset, ToolSelectionStore
from chasm.prep import masks, sdo
from chasm.prep.errors import PrepError

log = logging.getLogger(__name__)

Status = Literal["done", "skipped", "failed"]


@dataclass(frozen=True)
class Result:
    date: str
    status: Status
    error: str | None = None


def _wanted(date: str, dates: Collection[str] | None, year: int | None) -> bool:
    return (dates is None or date in dates) and (year is None or year_of(date) == year)


# ------------------------------------------------------------------------------------ masks


@dataclass(frozen=True)
class MaskJob:
    date: str
    drawing: Path
    annotation: Path
    output: Path


@dataclass(frozen=True)
class MaskPlan:
    found: int  # drawings considered (after the date and year filters)
    todo: list[MaskJob]
    skipped: list[MaskJob]  # output exists
    unannotated: list[str]  # dates with a drawing but no annotation file
    duplicates: dict[str, list[str]]  # date -> drawing names, when a day has several drawings


def mask_output(out_dir: Path, date: str) -> Path:
    return out_dir / f"{date}.npy"


def plan_masks(
    drawings_dir: Path,
    selections_dir: Path,
    out_dir: Path,
    *,
    dates: Collection[str] | None = None,
    year: int | None = None,
    force: bool = False,
    limit: int | None = None,
) -> MaskPlan:
    """Which days get a mask. A day with two drawings uses the earliest one (and is reported)."""
    drawings = DrawingsDataset(drawings_dir)
    store = ToolSelectionStore(selections_dir)
    by_date: dict[str, list[Path]] = {}
    for drawing in drawings:  # sorted by date then time
        if drawing.date and _wanted(drawing.date, dates, year):
            by_date.setdefault(drawing.date, []).append(drawing.path)
    todo: list[MaskJob] = []
    skipped: list[MaskJob] = []
    unannotated: list[str] = []
    duplicates = {d: [p.name for p in ps] for d, ps in by_date.items() if len(ps) > 1}
    for date, paths in sorted(by_date.items()):
        annotation = next((a for a in (store.find(p) for p in paths) if a), None)
        if annotation is None:
            unannotated.append(date)
            continue
        job = MaskJob(date, paths[0], annotation, mask_output(out_dir, date))
        (skipped if job.output.exists() and not force else todo).append(job)
    if limit is not None:
        todo = todo[:limit]
    return MaskPlan(len(by_date), todo, skipped, unannotated, duplicates)


def run_masks(
    jobs: list[MaskJob],
    *,
    size: int = masks.SIZE,
    include_flagged: bool = True,
    zenodo_layout: bool = False,
    params: masks.HoughParams | None = None,
) -> Iterator[Result]:
    for job in jobs:
        try:
            built = masks.build_mask(
                job.drawing,
                job.annotation,
                size=size,
                include_flagged=include_flagged,
                params=params,
            )
            masks.save_mask(job.output, built.mask, zenodo_layout=zenodo_layout)
        except (PrepError, DataError, OSError, ValueError) as exc:
            log.warning("%s: %s", job.date, exc)
            yield Result(job.date, "failed", str(exc))
        except Exception as exc:  # per-item boundary: one bad file must not abort the batch
            log.exception("%s: unexpected error", job.date)
            yield Result(job.date, "failed", f"{type(exc).__name__}: {exc}")
        else:
            yield Result(job.date, "done")


# ------------------------------------------------------------------------------------ cubes


@dataclass(frozen=True)
class CubeJob:
    date: str
    output: Path


@dataclass(frozen=True)
class CubePlan:
    found: int
    todo: list[CubeJob]
    skipped: list[CubeJob]


def cube_output(out_dir: Path, date: str) -> Path:
    return out_dir / f"{date}.npy"


def plan_cubes(
    dates: Collection[str],
    out_dir: Path,
    *,
    year: int | None = None,
    force: bool = False,
    limit: int | None = None,
) -> CubePlan:
    days = sorted(d for d in set(dates) if _wanted(d, None, year))
    todo: list[CubeJob] = []
    skipped: list[CubeJob] = []
    for date in days:
        job = CubeJob(date, cube_output(out_dir, date))
        (skipped if job.output.exists() and not force else todo).append(job)
    if limit is not None:
        todo = todo[:limit]
    return CubePlan(len(days), todo, skipped)


def build_cube(dataset: SdoDataset, date: str) -> np.ndarray:
    """The normalized `(8, H, W)` float16 cube of one day (model input range, `[-1, 1]`)."""
    maps = {}
    for wavelength in WAVELENGTHS:
        path = dataset.aia_path(date, wavelength)
        if not path.is_file():
            raise PrepError(f"missing {path.name} for wavelength {wavelength}")
        maps[wavelength] = read_fits(path)
    return sdo.to_model_input(maps).astype(np.float16)


def run_cubes(dataset: SdoDataset, jobs: list[CubeJob]) -> Iterator[Result]:
    for job in jobs:
        try:
            save_npy(job.output, build_cube(dataset, job.date))
        except (PrepError, DataError, OSError, ValueError) as exc:
            log.warning("%s: %s", job.date, exc)
            yield Result(job.date, "failed", str(exc))
        except Exception as exc:  # per-item boundary
            log.exception("%s: unexpected error", job.date)
            yield Result(job.date, "failed", f"{type(exc).__name__}: {exc}")
        else:
            yield Result(job.date, "done")
