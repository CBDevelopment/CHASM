"""A synthetic 512x512 SDO dataset (valid FITS with RSUN_OBS, masks, dates) for the eval tests."""

from pathlib import Path

import numpy as np
from astropy.io import fits

from chasm.data.sdo import WAVELENGTHS, SdoDataset
from tests.sdo_dataset import write_dates

SIZE = 512
TRAIN = ["2017-01-02", "2017-03-05"]
TEST = ["2017-11-20", "2019-12-01"]
RAW_DAY = "2019-11-15"  # one of its maps is not 512 px


def write_map(path: Path, size: int, seed: int, rsun_obs: float = 960.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.random.default_rng(seed).uniform(0, 300, (size, size)).astype(np.float32)
    hdu = fits.PrimaryHDU(data)
    hdu.header["RSUN_OBS"] = rsun_obs
    hdu.header["R_SUN"] = size / 2.2
    hdu.header["DATE-OBS"] = "2017-01-01T00:00:00"
    hdu.writeto(path, overwrite=True)


def write_day(root: Path, day: str, *, raw: bool = False) -> None:
    ds = SdoDataset(root)
    seed = int(day.replace("-", "")) % 1000
    for i, wl in enumerate(WAVELENGTHS):
        write_map(ds.aia_path(day, wl), 600 if raw and wl == 94 else SIZE, seed + i)
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[100:200, 150:300] = 1  # north-up image order, like the published masks
    ds.mask_path(day).parent.mkdir(parents=True, exist_ok=True)
    np.save(ds.mask_path(day), mask)


def build(root: Path, *, with_raw_day: bool = False) -> list[str]:
    days = [*TRAIN, *TEST]
    for day in days:
        write_day(root, day)
    if with_raw_day:
        write_day(root, RAW_DAY, raw=True)
        days.append(RAW_DAY)
    write_dates(root, "1112", sorted(days))
    return sorted(days)


def write_predictions(folder: Path, root: Path, days: list[str], *, perfect: bool) -> None:
    """Saved predictions: the label itself (perfect) or its inverse (all wrong)."""
    folder.mkdir(parents=True, exist_ok=True)
    ds = SdoDataset(root)
    for day in days:
        label = ds.read_label(day).astype(np.float32)
        np.save(folder / f"{day}.npy", label if perfect else 1.0 - label)
