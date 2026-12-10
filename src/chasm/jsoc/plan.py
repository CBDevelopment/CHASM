"""What to ask JSOC for: queries, the tolerance rule and the work list. Light (stdlib only).

One item is one (day, channel): AIA 94/131/171/193/211/304/335 from `aia.lev1_euv_12s` and the HMI
line-of-sight magnetogram (6173) from `hmi.M_720s`, the same eight maps `SdoDataset` reads. The
query is the old downloader's: a single time in the record selector, so JSOC returns the record in
that time slot. Times are UTC; JSOC's TAI-UTC offset (tens of seconds) is ignored, far below any
tolerance in minutes.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from chasm.data.names import drawing_time, find_images
from chasm.data.sdo import WAVELENGTHS, SdoDataset

AIA_SERIES = "aia.lev1_euv_12s"
HMI_SERIES = "hmi.M_720s"
HMI = 6173
DEFAULT_TOLERANCE_MINUTES = 60
DEFAULT_TIME = "00:00"  # for a date with neither a time in the file nor a drawing
# Header keys the old downloader asked JSOC for and wrote into the exported FITS (the export
# comes without them); T_REC is only read, to find the record closest to the requested time.
WCS_KEYS = (
    "CDELT1",
    "CDELT2",
    "CRPIX1",
    "CRPIX2",
    "CRVAL1",
    "CRVAL2",
    "CTYPE1",
    "CTYPE2",
    "CUNIT1",
    "CUNIT2",
    "RSUN_OBS",
    "DSUN_OBS",
    "DATE__OBS",
    "DATE-OBS",
    "T_OBS",
    "TELESCOP",
    "INSTRUME",
)
QUERY_KEYS = ("T_REC", *WCS_KEYS)
# Per channel and day: one metadata query, one export request, one file download (JSOC then
# also polls the export's status, which is not counted here).
REQUESTS_PER_ITEM = 3


class JsocError(Exception):
    """A JSOC plan, query or download failed."""


def tolerance_rule(minutes: float) -> str:
    return (
        f"A channel counts as available when JSOC has a record whose T_REC is within "
        f"{minutes:g} minutes of the requested time (inclusive); the closest one is exported, "
        "otherwise the day and channel are reported as unavailable."
    )


def dataset(when: datetime, wavelength: int) -> str:
    """The JSOC record set of one map: `aia.lev1_euv_12s[2017-01-01T03:30:00Z][171]{image}`."""
    if wavelength not in WAVELENGTHS:
        raise JsocError(f"unsupported channel {wavelength}")
    stamp = f"{when:%Y-%m-%dT%H:%M:%S}Z"
    if wavelength == HMI:
        return f"{HMI_SERIES}[{stamp}]{{magnetogram}}"
    return f"{AIA_SERIES}[{stamp}][{wavelength}]{{image}}"


_JSOC_TIME = re.compile(
    r"(\d{4})[.-](\d{2})[.-](\d{2})[_T](\d{2}):(\d{2}):(\d{2})(?:\.\d+)?(?:_?(?:TAI|UTC|Z))?\s*$"
)


def parse_jsoc_time(text: object) -> datetime | None:
    """`2017.01.01_03:36:00_TAI` or `2017-01-01T03:36:01.34Z` -> naive UTC datetime, else None."""
    m = _JSOC_TIME.match(str(text).strip())
    if not m:
        return None
    try:
        year, month, day, hour, minute, second = (int(g) for g in m.groups())
        return datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None


def offset_minutes(requested: datetime, t_rec: object) -> float | None:
    """Absolute difference in minutes between `requested` and a record's T_REC, or None."""
    found = parse_jsoc_time(t_rec)
    return None if found is None else abs((found - requested).total_seconds()) / 60


def pick_record(
    records: Sequence[Mapping[str, object]], requested: datetime, tolerance: float
) -> tuple[Mapping[str, object] | None, float | None]:
    """The record closest to `requested` and its offset; the record is None when even the
    closest is farther than `tolerance` minutes (the offset still says how far it was)."""
    best: Mapping[str, object] | None = None
    best_offset: float | None = None
    for record in records:
        off = offset_minutes(requested, record.get("T_REC"))
        if off is not None and (best_offset is None or off < best_offset):
            best, best_offset = record, off
    if best is None or best_offset is None or best_offset > tolerance:
        return None, best_offset
    return best, best_offset


# ------------------------------------------------------------------------------ work list


@dataclass(frozen=True)
class Item:
    day: str
    when: datetime
    wavelength: int
    output: Path  # OUT/aia/<year>/<wavelength>/<day>.fits, the 512 px map

    @property
    def query(self) -> str:
        return dataset(self.when, self.wavelength)


def parse_time(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", text.strip())
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        raise JsocError(f"bad time {text!r}: use HH:MM")
    return int(m.group(1)), int(m.group(2))


def read_times(path: Path, default_time: str = DEFAULT_TIME) -> dict[str, datetime | None]:
    """Days from a file, one per line: `YYYY-MM-DD` or `YYYY-MM-DDTHH:MM` (`#` comments, blank
    lines, BOM and CRLF are fine). A date alone maps to None (time decided later)."""
    parse_time(default_time)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise JsocError(f"Cannot read {path}: {type(exc).__name__}") from exc
    days: dict[str, datetime | None] = {}
    bad: list[int] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            when = datetime.fromisoformat(line)
        except ValueError:
            bad.append(number)
            continue
        has_time = "T" in line or " " in line
        day = f"{when:%Y-%m-%d}"
        if has_time:
            days.setdefault(day, when.replace(tzinfo=None, second=0, microsecond=0))
        else:
            days.setdefault(day, None)
    if bad:
        raise JsocError(f"{path}: not a date (YYYY-MM-DD or YYYY-MM-DDTHH:MM) on line(s) {bad[:5]}")
    return days


def drawing_times(drawings_dir: Path, year: int | None = None) -> dict[str, datetime]:
    """Day -> time of the earliest drawing of that day, from the drawing file names."""
    if not drawings_dir.is_dir():
        return {}
    found: dict[str, datetime] = {}
    for path in find_images(drawings_dir):
        when = drawing_time(path.name)
        if when is None or (year is not None and when.year != year):
            continue
        day = f"{when:%Y-%m-%d}"
        if day not in found or when < found[day]:
            found[day] = when
    return dict(sorted(found.items()))


def resolve_times(
    *,
    days_file: Path | None,
    year: int | None,
    drawings_dir: Path,
    default_time: str = DEFAULT_TIME,
) -> dict[str, datetime]:
    """Day -> the time to ask JSOC for.

    A time written in the dates file wins, then the day's drawing (earliest), then
    `default_time`. With only `year`, the days are the drawings of that year.
    """
    from_drawings = drawing_times(drawings_dir, year)
    hour, minute = parse_time(default_time)
    if days_file is None:
        if year is None:
            raise JsocError("give --dates FILE or --year YYYY")
        if not from_drawings:
            raise JsocError(
                f"No drawings of {year} under {drawings_dir}; "
                "pass --dates FILE or --drawings DIR with the drawings"
            )
        return from_drawings
    out: dict[str, datetime] = {}
    for day, when in sorted(read_times(days_file, default_time).items()):
        if year is not None and int(day[:4]) != year:
            continue
        if when is None:
            when = from_drawings.get(day) or datetime(
                int(day[:4]), int(day[5:7]), int(day[8:10]), hour, minute
            )
        out[day] = when
    return out


def build_items(
    times: Mapping[str, datetime],
    out_dir: Path,
    wavelengths: Iterable[int] = WAVELENGTHS,
) -> list[Item]:
    dataset_ = SdoDataset(out_dir)
    channels = tuple(wavelengths)
    return [
        Item(day, when, wl, dataset_.aia_path(day, wl))
        for day, when in sorted(times.items())
        for wl in channels
    ]
