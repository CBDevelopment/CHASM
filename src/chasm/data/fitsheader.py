"""Observation times from FITS headers, read without astropy (so a base install can use them).

A FITS header is plain text: 2880-byte blocks of 80-character cards that end with `END`. Only the
headers are parsed; pixel data is skipped by seeking, so truncated or tile-compressed files (whose
image header sits in the second HDU) are fine and a 4096 px file costs the same as a 512 px one.
"""

import math
import re
from datetime import UTC, datetime
from pathlib import Path

from chasm.data.errors import DataError

BLOCK = 2880
CARD = 80
MAX_HDUS = 8  # the published files have 1 or 2; refuse to walk an endless or hostile file
MAX_BLOCKS = 40  # per header (1600 cards)
# Header keywords in the order they are trusted. The `T_OBS` / `T_REC` of HMI are TAI strings
# ("2017.01.11_03:47:52_TAI") and are ignored: they differ from UTC by tens of seconds.
TIME_KEYS = ("DATE-OBS", "DATE_OBS", "T_OBS", "T_REC")

_CARD_VALUE = re.compile(r"^'((?:[^']|'')*)'|^([^/\s]+)")


def _parse_card(card: str) -> tuple[str, str] | None:
    """`(keyword, value)` of a `KEY     = value / comment` card, else None."""
    if card[8:10] != "= ":
        return None
    match = _CARD_VALUE.match(card[10:].strip())
    if match is None:
        return None
    text = match.group(1)
    return card[:8].strip(), (text.replace("''", "'").strip() if text is not None else match[2])


def _read_header(handle: "_Reader") -> dict[str, str] | None:
    """The cards of the header at the current position, or None at the end of the file."""
    values: dict[str, str] = {}
    for _ in range(MAX_BLOCKS):
        block = handle.read(BLOCK)
        if len(block) < BLOCK:
            return values if values else None
        text = block.decode("ascii", errors="replace")
        for start in range(0, BLOCK, CARD):
            card = text[start : start + CARD]
            if card.startswith("END") and not card[3:].strip():
                return values
            parsed = _parse_card(card)
            if parsed is not None and parsed[0] not in values:
                values[parsed[0]] = parsed[1]
    raise DataError("FITS header has no END card")


def _data_bytes(header: dict[str, str]) -> int:
    """Size of the data unit that follows a header (padded to whole blocks)."""
    try:
        naxis = int(header.get("NAXIS", "0"))
        shape = [int(header[f"NAXIS{i}"]) for i in range(1, naxis + 1)]
        bitpix = abs(int(header.get("BITPIX", "8")))
        pcount = int(header.get("PCOUNT", "0"))
        gcount = int(header.get("GCOUNT", "1"))
    except (ValueError, KeyError) as exc:
        raise DataError("FITS header has unreadable NAXIS/BITPIX") from exc
    if naxis == 0:
        return 0
    size = (bitpix // 8) * gcount * (pcount + math.prod(shape))
    return -(-size // BLOCK) * BLOCK


class _Reader:
    """The two file operations the header walk needs (a thin seam for the real file)."""

    def __init__(self, path: Path) -> None:
        self._file = path.open("rb")

    def read(self, n: int) -> bytes:
        return self._file.read(n)

    def skip(self, n: int) -> None:
        self._file.seek(n, 1)

    def close(self) -> None:
        self._file.close()


def parse_fits_time(text: str) -> datetime | None:
    """A UTC datetime from an ISO-like FITS time (`2017-01-11T03:49:59.12Z`), else None."""
    value = text.strip()
    if not re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", value):
        return None  # e.g. HMI's "2017.01.11_03:47:52_TAI"
    try:
        parsed = datetime.fromisoformat(value.removesuffix("Z"))
    except ValueError:
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def read_observation_time(path: str | Path) -> datetime:
    """When the map was observed (UTC), from the first usable header time in the file.

    Tries `DATE-OBS`, `DATE_OBS`, `T_OBS`, `T_REC` of every HDU, in that order. Raises
    `DataError` when the file cannot be read or has no ISO time.
    """
    path = Path(path)
    headers: list[dict[str, str]] = []
    try:
        reader = _Reader(path)
    except OSError as exc:
        raise DataError(f"Cannot read {path.name}: {type(exc).__name__}") from exc
    try:
        for _ in range(MAX_HDUS):
            header = _read_header(reader)
            if header is None:
                break
            headers.append(header)
            reader.skip(_data_bytes(header))
    except (OSError, ValueError) as exc:
        raise DataError(f"Cannot read {path.name}: {type(exc).__name__}") from exc
    finally:
        reader.close()
    for key in TIME_KEYS:
        for header in headers:
            if key in header and (when := parse_fits_time(header[key])) is not None:
                return when
    raise DataError(f"{path.name}: no observation time in the header")
