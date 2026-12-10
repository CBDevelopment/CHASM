"""Raw Level-1 SDO FITS -> the preprocessed 512 x 512 maps of the Zenodo download (sunpy).

A port of `prepMap` from `chronnos/data/convert.py`: rotate to solar north, recenter on the Sun,
and rescale so the solar disk fills `1 / (1 + PADDING_FACTOR)` of the frame (limb at
`512 / 2.2` = 232.73 px, centre at pixel 255.5), cubic interpolation, regions outside the raw
frame set to 0. Header evidence (`chasm prep sdo --raw` was built from it): the preprocessed AIA
files published on Zenodo are plain DN, i.e. they have NO exposure normalization and NO
degradation correction (disk medians of a converted raw map match the neighbouring preprocessed
days, 196 vs 195-201 DN in 171 A), so that is the default here. `calibrate=True` applies the old
`getMapData` calibration (aiapy degradation correction, divided by exposure time) instead; files
made that way do NOT match the published ones. HMI maps only get the off-limb zeroing of the old
code.

Storage orientation is the one sunpy gives (row 0 = south), like every FITS in the download.

This module needs the `sdo` extra (sunpy, aiapy, astropy) and is imported only on demand.
"""

import datetime as dt
import functools
import logging
import warnings
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import astropy.units as u
import numpy as np
import numpy.typing as npt
from astropy.coordinates import SkyCoord
from astropy.io import fits
from sunpy.map import Map, all_coordinates_from_map

from chasm.data.dates import year_of
from chasm.data.errors import DataError
from chasm.data.sdo import WAVELENGTHS, SdoDataset
from chasm.prep.errors import PrepError
from chasm.prep.sdo import OUT_SIZE, PADDING_FACTOR

log = logging.getLogger(__name__)

Status = Literal["done", "skipped", "failed"]
HMI = 6173
# The published files: Hcompress tiles of 16 rows x 512 columns.
_TILE = (16, OUT_SIZE)


def image_size(path: str | Path) -> int:
    """`NAXIS1` of the first image extension, from the header only (4096 raw, 512 prepared)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with fits.open(path, memmap=False) as hdus:
                for hdu in hdus:
                    if int(hdu.header.get("NAXIS", 0)) >= 2:
                        return int(hdu.header["NAXIS1"])
    except Exception as exc:
        raise DataError(f"Cannot read {Path(path).name}: {type(exc).__name__}: {exc}") from exc
    raise DataError(f"{Path(path).name}: no image data")


def is_raw(path: str | Path, resolution: int = OUT_SIZE) -> bool:
    """True when the file's image is larger than the preprocessed `resolution` px."""
    return image_size(path) > resolution


def load_correction_table(path: str | Path | None) -> Any:
    """The AIA degradation table, from a local `aia_V*_response_table.txt` (no network).

    With `path=None` aiapy downloads its default table from the SSW mirrors (one small file,
    cached in sunpy's data directory; set `SUNPY_DOWNLOADDIR` to choose where).
    """
    from aiapy.calibrate.utils import get_correction_table

    try:
        return get_correction_table(Path(path) if path is not None else "SSW")
    except Exception as exc:
        raise PrepError(
            f"Cannot load the AIA correction table: {type(exc).__name__}: {exc}"
        ) from exc


def prep_map(s_map: Any, resolution: int = OUT_SIZE, padding_factor: float = PADDING_FACTOR) -> Any:
    """`prepMap` of the old code: north up, Sun centred, limb at `resolution / (2 + 2 * padding)`.

    Returns a sunpy map of exactly `resolution` x `resolution` pixels with `R_SUN` (pixels)
    set in its header. Cubic interpolation, `missing=0`; NaN is replaced by 0 first.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_obs_pix = (1 + padding_factor) * (s_map.rsun_obs / s_map.scale[0]).value
        scale_factor = resolution / (2 * r_obs_pix)
        s_map = Map(np.nan_to_num(s_map.data).astype(np.float32), s_map.meta)
        s_map = s_map.rotate(recenter=True, scale=scale_factor, missing=0, order=3)
        half = (resolution / 2) * s_map.scale[0].value
        frame = s_map.coordinate_frame
        s_map = s_map.submap(
            SkyCoord(-half * u.arcsec, -half * u.arcsec, frame=frame),
            top_right=SkyCoord(half * u.arcsec, half * u.arcsec, frame=frame),
        )
        # drop the overlap the submap leaves
        pad_x = s_map.data.shape[0] - resolution
        pad_y = s_map.data.shape[1] - resolution
        s_map = s_map.submap(
            bottom_left=[pad_x // 2, pad_y // 2] * u.pix,
            top_right=[pad_x // 2 + resolution - 1, pad_y // 2 + resolution - 1] * u.pix,
        )
    if s_map.data.shape != (resolution, resolution):
        raise PrepError(f"prepared map has shape {s_map.data.shape}, expected {resolution}^2")
    s_map.meta["r_sun"] = s_map.rsun_obs.value / s_map.meta["cdelt1"]
    return s_map


def zero_off_limb(s_map: Any) -> npt.NDArray[np.float32]:
    """The map data with every pixel beyond the solar limb set to 0 (the old code's HMI step)."""
    data = np.nan_to_num(np.asarray(s_map.data)).astype(np.float32)
    coords = all_coordinates_from_map(s_map)
    radius = np.sqrt(coords.Tx**2 + coords.Ty**2) / s_map.rsun_obs
    data[np.asarray(radius.to_value(u.one)) > 1] = 0
    return data


def calibrate_aia(s_map: Any, table: Any) -> Any:
    """Degradation correction, then division by the exposure time (old `getMapData`)."""
    from aiapy.calibrate import correct_degradation

    exptime = float(s_map.meta["exptime"])
    corrected = correct_degradation(s_map, correction_table=table)
    meta = dict(corrected.meta)
    meta["exptime"] = 1.0
    meta["bunit"] = "DN/s"
    meta["history"] = "chasm: degradation corrected (aiapy), divided by exposure time"
    return Map(np.nan_to_num(corrected.data).astype(np.float32) / np.float32(exptime), meta)


def convert_map(
    s_map: Any,
    *,
    resolution: int = OUT_SIZE,
    calibrate: bool = False,
    correction_table: Any = None,
) -> Any:
    """One raw map -> the prepared map (see the module docstring)."""
    wavelength = int(s_map.wavelength.to_value(u.angstrom))
    if wavelength not in WAVELENGTHS:
        raise PrepError(f"unsupported wavelength {wavelength}")
    out = prep_map(s_map, resolution)
    if wavelength == HMI:
        return Map(zero_off_limb(out), out.meta)
    if calibrate:
        if correction_table is None:
            raise PrepError("calibrate=True needs a correction table")
        out = calibrate_aia(out, correction_table)
    return out


def _compressed_hdu() -> Any:
    """`CompImageHDU` set up like the published files: HCOMPRESS_1, 16 x 512 tiles, no dither."""
    return functools.partial(
        fits.CompImageHDU, compression_type="HCOMPRESS_1", tile_shape=_TILE, quantize_method=-1
    )


def write_fits(s_map: Any, dst: str | Path) -> Path:
    """Write the map as a float32 tile-compressed image HDU (what the published files use).

    Atomic: a `.part` file is renamed over `dst`; nothing else is touched.
    """
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    try:
        with warnings.catch_warnings():  # sunpy complains about the long header keys it drops
            warnings.simplefilter("ignore")
            s_map.save(str(tmp), filetype="fits", hdu_type=_compressed_hdu(), overwrite=True)
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def convert_file(
    src: str | Path,
    dst: str | Path,
    *,
    resolution: int = OUT_SIZE,
    calibrate: bool = False,
    correction_table: Any = None,
) -> Path:
    """Convert one raw FITS file to `dst`. Refuses to write over `src`."""
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise PrepError(f"refusing to overwrite the source file {src}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s_map = Map(str(src))
    except Exception as exc:
        raise PrepError(f"Cannot read {src.name}: {type(exc).__name__}: {exc}") from exc
    out = convert_map(
        s_map, resolution=resolution, calibrate=calibrate, correction_table=correction_table
    )
    return write_fits(out, dst)


# ------------------------------------------------------------------------------ batch


@dataclass(frozen=True)
class RawJob:
    date: str
    wavelength: int
    src: Path
    output: Path


@dataclass(frozen=True)
class RawPlan:
    found: int  # FITS files looked at (after the date and year filters)
    prepared: int  # already preprocessed (not raw): left alone
    todo: list[RawJob]
    skipped: list[RawJob]  # output exists
    unreadable: dict[str, str]  # file name -> why its header could not be read


@dataclass(frozen=True)
class RawResult:
    date: str
    wavelength: int
    status: Status
    error: str | None = None


def raw_output(out_dir: Path, date: str, wavelength: int) -> Path:
    """`OUT/aia/<year>/<wavelength>/<date>.fits`: the layout `SdoDataset` reads."""
    return SdoDataset(out_dir).aia_path(date, wavelength)


def _is_day(name: str) -> bool:
    try:
        dt.date.fromisoformat(name)
    except ValueError:
        return False
    return len(name) == 10


def plan_raw(
    src_dir: Path,
    out_dir: Path,
    *,
    dates: Collection[str] | None = None,
    year: int | None = None,
    wavelengths: Sequence[int] = WAVELENGTHS,
    force: bool = False,
    limit: int | None = None,
    resolution: int = OUT_SIZE,
) -> RawPlan:
    """Find the raw files under `src_dir/aia` (by image size) and decide what to convert.

    `out_dir` must not be the source tree: the originals are never overwritten.
    """
    root = (src_dir / "aia").resolve()
    out_root = (out_dir / "aia").resolve()
    if out_root == root or root in out_root.parents or out_dir.resolve() == src_dir.resolve():
        raise PrepError("--out must be a different folder than the source data")
    found = prepared = 0
    todo: list[RawJob] = []
    skipped: list[RawJob] = []
    unreadable: dict[str, str] = {}
    for wavelength in wavelengths:
        for path in sorted(root.glob(f"*/{wavelength}/*.fits")):
            date = path.stem
            if not _is_day(date) or path.parent.parent.name != str(year_of(date)):
                continue
            if (dates is not None and date not in dates) or (
                year is not None and year_of(date) != year
            ):
                continue
            found += 1
            try:
                raw = is_raw(path, resolution)
            except DataError as exc:
                unreadable[path.name] = str(exc)
                continue
            if not raw:
                prepared += 1
                continue
            job = RawJob(date, wavelength, path, raw_output(out_dir, date, wavelength))
            (skipped if job.output.exists() and not force else todo).append(job)
    todo.sort(key=lambda j: (j.date, j.wavelength))
    if limit is not None:
        todo = todo[:limit]
    return RawPlan(found, prepared, todo, skipped, unreadable)


def run_raw(
    jobs: Sequence[RawJob],
    *,
    resolution: int = OUT_SIZE,
    calibrate: bool = False,
    correction_table: Any = None,
) -> Iterator[RawResult]:
    """Convert each job; one failing file never stops the rest."""
    for job in jobs:
        try:
            convert_file(
                job.src,
                job.output,
                resolution=resolution,
                calibrate=calibrate,
                correction_table=correction_table,
            )
        except (PrepError, DataError, OSError, ValueError) as exc:
            log.warning("%s %s: %s", job.date, job.wavelength, exc)
            yield RawResult(job.date, job.wavelength, "failed", str(exc))
        except Exception as exc:  # per-item boundary
            log.exception("%s %s: unexpected error", job.date, job.wavelength)
            yield RawResult(job.date, job.wavelength, "failed", f"{type(exc).__name__}: {exc}")
        else:
            yield RawResult(job.date, job.wavelength, "done")


def disk_geometry(path: str | Path) -> tuple[float, float, float]:
    """`(radius_px, centre_x, centre_y)` of the Sun from a prepared file's header (0-based px)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        header = fits.getheader(path, ext=1)
    return (
        float(header["RSUN_OBS"]) / float(header["CDELT1"]),
        float(header["CRPIX1"]) - 1.0,
        float(header["CRPIX2"]) - 1.0,
    )


__all__ = [
    "RawJob",
    "RawPlan",
    "RawResult",
    "calibrate_aia",
    "convert_file",
    "convert_map",
    "disk_geometry",
    "image_size",
    "is_raw",
    "load_correction_table",
    "plan_raw",
    "prep_map",
    "raw_output",
    "run_raw",
    "write_fits",
    "zero_off_limb",
]
