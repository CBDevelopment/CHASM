"""Synthetic tool selections and header-only FITS files for the date-list tests.

No astropy and no OpenCV: a FITS file here is just the text header (the date code reads nothing
else), written as a tile-compressed file would be: an empty primary HDU, then the image HDU.
"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from chasm.data.npz import save_npz
from chasm.data.sdo import WAVELENGTHS

BLOCK = 2880
BASE = datetime(2017, 1, 2, 3, 30)


def card(key: str, value: object) -> str:
    text = f"'{value}'" if isinstance(value, str) else str(value)
    return f"{key:<8}= {text}".ljust(80)


def header(*cards: str) -> bytes:
    body = "".join(cards) + "END".ljust(80)
    return body.ljust(-(-len(body) // BLOCK) * BLOCK).encode("ascii")


def fits_bytes(date_obs: str, extra: tuple[str, ...] = ()) -> bytes:
    primary = header(card("SIMPLE", "T"), card("BITPIX", 8), card("NAXIS", 0))
    image = header(
        card("XTENSION", "BINTABLE"),
        card("BITPIX", 8),
        card("NAXIS", 2),
        card("NAXIS1", 4),
        card("NAXIS2", 2),
        card("PCOUNT", 0),
        card("GCOUNT", 1),
        card("DATE-OBS", date_obs),
        *extra,
    )
    return primary + image + b"\0" * BLOCK


def iso(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%S.00Z")


def write_fits(root: Path, date: str, wavelength: int, when: datetime | str) -> Path:
    path = root / "aia" / date[:4] / str(wavelength) / f"{date}.fits"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(fits_bytes(when if isinstance(when, str) else iso(when)))
    return path


def write_maps(
    root: Path,
    date: str,
    *,
    skip: tuple[int, ...] = (),
    shift: dict[int, timedelta] | None = None,
    hmi_offset: timedelta = timedelta(minutes=4),
) -> None:
    """All eight maps of a day at the same time; `shift` moves chosen wavelengths."""
    start = datetime.fromisoformat(date) + timedelta(hours=3, minutes=50)
    for wavelength in WAVELENGTHS:
        if wavelength in skip:
            continue
        when = start + (hmi_offset if wavelength == 6173 else timedelta(0))
        write_fits(root, date, wavelength, when + (shift or {}).get(wavelength, timedelta(0)))


def write_selection(
    root: Path,
    date: str,
    *,
    quality: str = "Good",
    sam: int = 2,
    true: int = 2,
    flag: bool | None = None,
) -> Path:
    """A tool-selection file with the four scalars (the date code never reads `info`)."""
    stamp = date.replace("-", "")
    path = root / date[:4] / f"DATA-boul_neutl_fd_{stamp}_0350.npz"
    save_npz(
        path,
        info=np.array([], dtype=np.float64),
        **{
            "SAM Detected": np.array(sam),
            "True CHs": np.array(true),
            "All Detected": np.array(sam == true if flag is None else flag),
            "Quality": np.array(quality),
        },
    )
    return path
