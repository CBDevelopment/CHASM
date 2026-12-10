"""Build a tiny synthetic SDO training dataset (valid FITS, npy masks, dates files) in a folder."""

from pathlib import Path

import numpy as np
from astropy.io import fits

from chasm.data.sdo import WAVELENGTHS, SdoDataset


def write_fits(path: Path, size: int = 8, value: float = 0.5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.full((size, size), value, dtype=np.float32)
    hdu = fits.PrimaryHDU(data)
    hdu.header["DATE-OBS"] = "2017-01-01T00:00:00"
    hdu.writeto(path, overwrite=True)


def write_mask(path: Path, size: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[:2] = 1
    np.save(path, mask)


def write_day(root: Path, day: str, *, skip: tuple[int, ...] = (), mask: bool = True) -> None:
    sdo = SdoDataset(root)
    for wl in WAVELENGTHS:
        if wl not in skip:
            write_fits(sdo.aia_path(day, wl))
    if mask:
        write_mask(sdo.mask_path(day))


def write_dates(root: Path, name: str, days: list[str], *, eol: str = "\n") -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / f"chasm_swpc_{name}_dates.txt").write_text(eol.join(days) + eol, encoding="utf-8")


DAYS = ["2017-01-02", "2017-03-05", "2017-11-20", "2019-12-01", "2019-06-10"]


def build(root: Path) -> list[str]:
    """971 = first 2 days, 1112 = first 4, 1407 = all 5; every file present."""
    for day in DAYS:
        write_day(root, day)
    write_dates(root, "971", DAYS[:2])
    write_dates(root, "1112", DAYS[:4])
    write_dates(root, "1407", DAYS)
    return DAYS
