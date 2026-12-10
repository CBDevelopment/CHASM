"""Pick one year of drawings from a `drawings/YYYY/...` tree. Light: no ML imports."""

import re
from pathlib import Path

from chasm.sam.checkpoints import SamError

YEAR = re.compile(r"\d{4}")


def parse_year(value: str) -> str:
    """`value` if it is a four-digit year, else `SamError`."""
    if not YEAR.fullmatch(value):
        raise SamError(f"--year must be a four-digit year like 2017, not {value!r}")
    return value


def available_years(input_dir: Path) -> list[str]:
    """Four-digit sub-folders of `input_dir`, sorted."""
    if not input_dir.is_dir():
        return []
    return sorted(p.name for p in input_dir.iterdir() if p.is_dir() and YEAR.fullmatch(p.name))


def year_dir(input_dir: Path, year: str) -> Path:
    """`input_dir/year`, or `SamError` naming the years that do exist."""
    parse_year(year)
    folder = input_dir / year
    if folder.is_dir():
        return folder
    years = available_years(input_dir)
    have = ", ".join(years) if years else "none (is INPUT_DIR the drawings folder?)"
    raise SamError(f"No folder {folder} for --year {year}. Years available in {input_dir}: {have}")
