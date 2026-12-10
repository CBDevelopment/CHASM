"""A synthetic training dataset: cached 512 px cubes plus masks and optional FITS (CPU tests)."""

from pathlib import Path

import numpy as np
from astropy.io import fits

from chasm.data.sdo import WAVELENGTHS, SdoDataset

DAYS = ["2017-01-02", "2017-02-03", "2017-03-05", "2017-04-06", "2017-11-20", "2017-12-01"]


def label(seed: int = 0) -> np.ndarray:
    """A mask that is not symmetric under flips: a block in the top-left corner."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((512, 512), dtype=np.uint8)
    r, c = (int(v) for v in rng.integers(20, 120, 2))
    mask[r : r + 150, c : c + 90] = 1
    return mask


def write_mask(root: Path, day: str, seed: int = 0) -> None:
    path = SdoDataset(root).mask_path(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, label(seed))


def write_cube(cubes_dir: Path, day: str, seed: int = 0) -> np.ndarray:
    cubes_dir.mkdir(parents=True, exist_ok=True)
    cube = np.random.default_rng(seed).uniform(-1, 1, (8, 512, 512)).astype(np.float16)
    np.save(cubes_dir / f"{day}.npy", cube)
    return cube


def write_fits(path: Path, size: int = 512, value: float = 50.0, rsun_obs: float = 960.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu = fits.PrimaryHDU(np.full((size, size), value, dtype=np.float32))
    hdu.header["RSUN_OBS"] = rsun_obs
    hdu.writeto(path, overwrite=True)


def write_fits_day(root: Path, day: str, size: int = 512, only: tuple[int, ...] = ()) -> None:
    sdo = SdoDataset(root)
    for wl in only or WAVELENGTHS:
        write_fits(sdo.aia_path(day, wl), size)


def write_dates(root: Path, name: str, days: list[str]) -> None:
    (root / f"chasm_swpc_{name}_dates.txt").write_text("\n".join(days) + "\n", encoding="utf-8")


def build(root: Path, cubes_dir: Path, days: list[str] = DAYS) -> list[str]:
    """Masks for every day, cached cubes for every day; dates files 971 = 1112 = 1407 = days."""
    root.mkdir(parents=True, exist_ok=True)
    for i, day in enumerate(days):
        write_mask(root, day, i)
        write_cube(cubes_dir, day, i)
    for name in ("971", "1112", "1407"):
        write_dates(root, name, days)
    return days
