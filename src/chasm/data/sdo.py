"""The SDO training inputs: eight preprocessed 512x512 maps per day plus the target mask.

Layout under a data root:

    aia/<year>/<wavelength>/<date>.fits                  wavelength in WAVELENGTHS (HMI is 6173)
    chasm_swpc_1407_input_masks/512/<date>.npy           binary whole-disk coronal hole mask

Orientation: the published masks are in image order (row 0 = solar north) while FITS arrays are
stored south first, so `SdoDataset.read_label` flips a mask vertically to line it up with the maps
(checked on real days: 193 intensity inside the flipped mask is 0.3x the rest of the disk, as
coronal holes should be; unflipped it is 0.7-0.95x). Model predictions are in map orientation.

`astropy` (the `train` extra) is imported only inside `read_fits`, so the base CLI never loads it.
"""

import io
import warnings
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from chasm.data.dates import year_of
from chasm.data.errors import DataError
from chasm.data.npz import load_npz

# AIA 94/131/171/193/211/304/335 and HMI line-of-sight magnetogram (6173), in channel order.
WAVELENGTHS = (94, 131, 171, 193, 211, 304, 335, 6173)
FRAME_PER_RSUN = 2.2  # the preprocessed frame is 2.2 solar radii wide (0.1 R_sun padding a side)
MASK_DIR = "chasm_swpc_1407_input_masks/512"

Array = npt.NDArray[Any]


@dataclass(frozen=True)
class Missing:
    """What a day lacks: wavelengths without a FITS file, and whether the mask is absent."""

    date: str
    wavelengths: tuple[int, ...] = ()
    mask: bool = False

    @property
    def ok(self) -> bool:
        return not self.wavelengths and not self.mask


@dataclass(frozen=True)
class SolarScale:
    """The size of the Sun in a map: `rsun_obs` arcsec, `rsun_px` pixels, in a `size` px frame."""

    rsun_obs: float
    rsun_px: float
    size: int

    @property
    def arcsec_per_pixel(self) -> float:
        return self.rsun_obs / self.rsun_px


class SdoDataset:
    """Paths and readers for the SDO maps and masks under `data_dir`.

    `extra_aia_dirs` are overlay roots with the same `aia/<year>/<wavelength>/<date>.fits` layout
    (for example the output of `chasm prep sdo --raw`). They are searched in the given order
    before `data_dir` and the first existing file wins, so a converted 512 px map replaces a raw
    one while `data_dir` itself is never written.
    """

    def __init__(self, data_dir: str | Path, extra_aia_dirs: Sequence[str | Path] = ()) -> None:
        self.root = Path(data_dir)
        self.extra_roots = tuple(Path(p) for p in extra_aia_dirs)

    @property
    def roots(self) -> tuple[Path, ...]:
        """The AIA search roots in priority order: the overlays, then the data folder."""
        return (*self.extra_roots, self.root)

    def aia_path(self, date: str, wavelength: int) -> Path:
        """The first existing file among the roots; the data folder's path when none exists."""
        rel = Path("aia") / str(year_of(date)) / str(wavelength) / f"{date}.fits"
        for root in self.roots:
            if (root / rel).is_file():
                return root / rel
        return self.root / rel

    def mask_path(self, date: str) -> Path:
        return self.root / MASK_DIR / f"{date}.npy"

    def read_label(self, date: str) -> npt.NDArray[np.bool_]:
        """The day's mask in the orientation of the FITS maps (flipped vertically, see above)."""
        return np.flipud(read_mask(self.mask_path(date)))

    def solar_scale(self, date: str, size: int = 512) -> SolarScale:
        """The day's solar size from the first of its maps that is a `size` px preprocessed one.

        A few published maps are still the raw 4096 px files, whose `R_SUN` is in raw pixels; they
        are skipped. Raises `DataError` when no map of the day has that size.
        """
        for wavelength in WAVELENGTHS:
            path = self.aia_path(date, wavelength)
            if path.is_file():
                scale = read_solar_scale(path)
                if scale.size == size:
                    return scale
        raise DataError(f"{date}: no {size} px map with a solar radius in its header")

    def missing(self, date: str) -> Missing:
        waves = tuple(w for w in WAVELENGTHS if not self.aia_path(date, w).is_file())
        return Missing(date, waves, not self.mask_path(date).is_file())

    def coverage(self, dates: Iterable[str]) -> list[Missing]:
        """One entry per date that lacks anything (complete days are not listed)."""
        return [m for m in (self.missing(d) for d in dates) if not m.ok]


def read_fits(path: str | Path) -> npt.NDArray[np.float32]:
    """The primary image of a FITS file as float32, read fully into memory (no memmap).

    Raises `DataError` for a missing, corrupt or image-less file. Nothing in the file is
    executed; only the pixel data is decoded.
    """
    path = Path(path)
    from astropy.io import fits  # lazy: `train` extra

    try:
        # astropy warns "File may have been truncated" on every tile-compressed file that is fine
        with warnings.catch_warnings(), fits.open(path, memmap=False) as hdus:
            warnings.simplefilter("ignore")
            data = next((h.data for h in hdus if h.data is not None and h.data.ndim >= 2), None)
            if data is None:
                raise DataError(f"{path.name}: no image data")
            return np.asarray(data, dtype=np.float32)
    except DataError:
        raise
    except Exception as exc:
        raise DataError(f"Cannot read {path.name}: {type(exc).__name__}: {exc}") from exc


def read_fits_shape(path: str | Path) -> tuple[int, int]:
    """`(rows, columns)` of the first image in a FITS file, from the header only (no pixel data).

    Raises `DataError` for a missing, corrupt or image-less file.
    """
    path = Path(path)
    from astropy.io import fits  # lazy: `train` extra

    try:
        with warnings.catch_warnings(), fits.open(path, memmap=False) as hdus:
            warnings.simplefilter("ignore")
            for hdu in hdus:
                if int(hdu.header.get("NAXIS", 0)) >= 2:
                    return int(hdu.header["NAXIS2"]), int(hdu.header["NAXIS1"])
    except Exception as exc:
        raise DataError(f"Cannot read {path.name}: {type(exc).__name__}: {exc}") from exc
    raise DataError(f"{path.name}: no image data")


def read_solar_scale(path: str | Path) -> SolarScale:
    """`RSUN_OBS` (arcsec) and `R_SUN` (pixels) from the image header of a FITS file.

    Reads the header only; `R_SUN` falls back to `size / 2.2` (see `FRAME_PER_RSUN`) when it is
    absent or inconsistent with the frame, as in the raw 4096 px files.
    Raises `DataError` when the file or `RSUN_OBS` is unusable.
    """
    path = Path(path)
    from astropy.io import fits  # lazy: `train` extra

    try:
        with warnings.catch_warnings(), fits.open(path, memmap=False) as hdus:
            warnings.simplefilter("ignore")
            header = next((h.header for h in hdus if "RSUN_OBS" in h.header), None)
            if header is None:
                raise DataError(f"{path.name}: no RSUN_OBS in any header")
            rsun_obs = float(header["RSUN_OBS"])
            size = int(header["NAXIS1"])
            rsun_px = float(header.get("R_SUN") or 0.0)
    except DataError:
        raise
    except Exception as exc:
        raise DataError(f"Cannot read {path.name}: {type(exc).__name__}: {exc}") from exc
    # The preprocessing puts the disk at 1/2.2 of the frame width. A missing or stale R_SUN (some
    # HMI maps keep raw-image header values) is replaced by that.
    nominal = size / FRAME_PER_RSUN
    if not rsun_px > 0 or abs(rsun_px - nominal) > 0.05 * nominal:
        rsun_px = nominal
    if not rsun_obs > 0:
        raise DataError(f"{path.name}: RSUN_OBS must be positive")
    return SolarScale(rsun_obs, rsun_px, size)


def read_mask(path: str | Path) -> npt.NDArray[np.bool_]:
    """A 2-D boolean mask from a `.npy` (or single-array `.npz`); never unpickles anything.

    A trailing channel of size 1, as in the published `(512, 512, 1)` masks, is dropped.
    """
    path = Path(path)
    try:
        if path.suffix == ".npz":
            members = [v for v in load_npz(path).values() if isinstance(v, np.ndarray)]
            if len(members) != 1:
                raise DataError(f"{path.name}: expected exactly one array")
            arr = members[0]
        else:
            arr = np.load(io.BytesIO(path.read_bytes()), allow_pickle=False)
    except DataError:
        raise
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise DataError(f"Cannot read {path.name}: {type(exc).__name__}") from exc
    if arr.ndim == 3 and arr.shape[2] == 1:  # the published masks are (512, 512, 1) int16
        arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.dtype == object:
        raise DataError(f"{path.name}: expected a 2-D mask, got shape {arr.shape}")
    return np.asarray(arr != 0)
