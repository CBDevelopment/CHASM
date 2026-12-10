"""The date lists of the CHASM-SWPC dataset variants (`chasm_swpc_<n>_dates.txt`).

One `YYYY-MM-DD` per line. The files are the source of truth for which days a variant contains
(971 is a subset of 1112, which is a subset of 1407). Training uses January to October of every
year and testing November and December (paper section 5).
"""

import re
from collections.abc import Iterable
from datetime import date
from pathlib import Path

from chasm.data.errors import DataError

DATASETS = ("971", "1112", "1407")
TEST_MONTHS = frozenset({11, 12})

_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def dates_file(data_dir: str | Path, name: str) -> Path:
    """`data/chasm_swpc_<name>_dates.txt`. Raises `DataError` for an unknown variant."""
    if name not in DATASETS:
        raise DataError(f"Unknown dataset {name!r}; choose one of {', '.join(DATASETS)}")
    return Path(data_dir) / f"chasm_swpc_{name}_dates.txt"


def year_of(day: str) -> int:
    """The year of a `YYYY-MM-DD` string."""
    return int(day[:4])


def _month_of(day: str) -> int:
    return int(day[5:7])


def read_dates(path: str | Path) -> list[str]:
    """Sorted, de-duplicated `YYYY-MM-DD` strings from a date list.

    Tolerates CRLF, a UTF-8 BOM, blank lines and surrounding spaces. A line that is not a real
    calendar date raises `DataError` naming the line numbers only (never the file's contents).
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise DataError(f"Cannot read {path}: {type(exc).__name__}") from exc
    days: set[str] = set()
    bad: list[int] = []
    for number, line in enumerate(text.splitlines(), start=1):
        item = line.strip()
        if not item:
            continue
        if _DATE.fullmatch(item) and _is_real(item):
            days.add(item)
        else:
            bad.append(number)
    if bad:
        shown = ", ".join(str(n) for n in bad[:10])
        more = f" (and {len(bad) - 10} more)" if len(bad) > 10 else ""
        raise DataError(f"{path.name}: malformed date on line {shown}{more}")
    return sorted(days)


def _is_real(day: str) -> bool:
    try:
        date.fromisoformat(day)
    except ValueError:
        return False
    return True


def split_by_month(dates: Iterable[str]) -> tuple[list[str], list[str]]:
    """`(train, test)`: months 1-10 train, months 11-12 test. Both sorted."""
    ordered = sorted(set(dates))
    test = [d for d in ordered if _month_of(d) in TEST_MONTHS]
    train = [d for d in ordered if _month_of(d) not in TEST_MONTHS]
    return train, test


def resolve_dates(spec: str | Path, data_dir: str | Path) -> list[str]:
    """Dates from `spec`: a dataset name (`971`, `1112`, `1407`) or the path of a dates file."""
    text = str(spec)
    path = dates_file(data_dir, text) if text in DATASETS else Path(text)
    return read_dates(path)
