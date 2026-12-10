"""File-name rules for the published CHASM-SWPC data (see docs/gui-data-formats.md).

Drawing:      boul_neutl_fd_YYYYMMDD_HHMM.jpg
SAM masks:    YYYY-MM-DDTHH-MM_SAMMask.npz   (our own pipeline: <stem>-SAM_masks.npz)
Annotations:  DATA-boul_neutl_fd_YYYYMMDD_HHMM.npz

Drawings, mask files and annotations are matched by date only.
"""

import re
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path, PurePath

from chasm.data.errors import DataError

# One definition of "what is a drawing image" and "what do SAM mask files look like", shared by
# every command and the GUI. Do not redefine these elsewhere (test_shared_data.py enforces it).
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
SAM_OUTPUT_SUFFIX = "-SAM_masks.npz"  # written by `chasm sam process-swpc`
SAM_PUBLISHED_SUFFIX = "_SAMMask.npz"  # as published on Zenodo
SAM_LEGACY_SUFFIX = "-masks.npz"  # produced by an older version of the SAM script
SAM_MASK_SUFFIXES = (SAM_PUBLISHED_SUFFIX, SAM_OUTPUT_SUFFIX, SAM_LEGACY_SUFFIX)

_DASHED = re.compile(r"(\d{4}-\d{2}-\d{2})")
_COMPACT = re.compile(r"(\d{8})")
_DRAWING = re.compile(r"boul_neutl_fd_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})")
# A drawing as NGDC publishes it: a PDF or a JPG with exactly this name, nothing around it.
_DRAWING_SOURCE = re.compile(r"boul_neutl_fd_\d{8}_\d{4}\.(?:jpg|pdf)")


def extract_date(name: str | PurePath) -> str | None:
    """First `YYYY-MM-DD` in `name`, else the first 8-digit run read as `YYYYMMDD`.

    The dashed form wins even if an 8-digit run appears earlier. Like the old GUI, the digits are
    not checked to form a real date (`12345678` -> `1234-56-78`).
    """
    text = str(name)
    if m := _DASHED.search(text):
        return m.group(1)
    if m := _COMPACT.search(text):
        raw = m.group(1)
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
    return None


def _label(candidate: str | PurePath) -> str:
    return candidate.name if isinstance(candidate, PurePath) else str(candidate)


def get_file_by_date[T: (str, PurePath)](name: str | PurePath, candidates: Iterable[T]) -> T | None:
    """The first candidate (in sorted order, so the result is deterministic) with the same date.

    Only the file name of a candidate is looked at, never the directories above it.
    """
    wanted = extract_date(_label(name))
    if wanted is None:
        return None
    for candidate in sorted(candidates, key=_label):
        if extract_date(_label(candidate)) == wanted:
            return candidate
    return None


def drawing_time(name: str | PurePath) -> datetime | None:
    """UTC time encoded in `boul_neutl_fd_YYYYMMDD_HHMM...`, or None if it doesn't parse."""
    m = _DRAWING.search(_label(name))
    if not m:
        return None
    try:
        year, month, day, hour, minute = (int(g) for g in m.groups())
        return datetime(year, month, day, hour, minute)
    except ValueError:
        return None


def drawing_source_time(name: str) -> datetime | None:
    """UTC time of an NGDC drawing file name (`boul_neutl_fd_YYYYMMDD_HHMM.jpg|pdf`, exact match
    and a real date), else None. Used to pick drawings out of a web directory listing."""
    if not _DRAWING_SOURCE.fullmatch(name):
        return None
    return drawing_time(name)


def drawing_file_name(when: datetime, suffix: str = ".jpg") -> str:
    """`datetime(2017, 1, 1, 3, 30)` -> `boul_neutl_fd_20170101_0330.jpg`."""
    return f"boul_neutl_fd_{when:%Y%m%d_%H%M}{suffix}"


def _stem(drawing_name: str | PurePath) -> str:
    return PurePath(_label(drawing_name)).stem


def selection_name(drawing_name: str | PurePath) -> str:
    """`boul_neutl_fd_20170101_0330.jpg` -> `DATA-boul_neutl_fd_20170101_0330.npz`."""
    return f"DATA-{_stem(drawing_name)}.npz"


def sam_mask_name(drawing_name: str | PurePath) -> str:
    """`boul_neutl_fd_20170101_0330.jpg` -> `2017-01-01T03-30_SAMMask.npz`.

    Raises `ValueError` if the drawing name carries no date and time.
    """
    when = drawing_time(drawing_name)
    if when is None:
        raise ValueError(f"No date and time in drawing name {str(drawing_name)!r}")
    return f"{when:%Y-%m-%dT%H-%M}_SAMMask.npz"


def is_image(path: str | Path) -> bool:
    """True for a drawing image file name (by extension, case-insensitive)."""
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def is_sam_output(path: str | Path) -> bool:
    """True for a mask file written by `chasm sam process-swpc` (`<stem>-SAM_masks.npz`)."""
    return Path(path).name.endswith(SAM_OUTPUT_SUFFIX)


def find_images(root: str | Path, *, recursive: bool = True) -> list[Path]:
    """Drawing image files under `root`, sorted. Raises `DataError` if it isn't a directory."""
    root = Path(root)
    if not root.is_dir():
        raise DataError(f"{root} is not a directory")
    candidates = root.rglob("*") if recursive else root.iterdir()
    return sorted(p for p in candidates if p.is_file() and is_image(p))


def sam_output_path(image: str | Path, root: str | Path, out_dir: str | Path) -> Path:
    """`root/2017/a.png` -> `out_dir/2017/a-SAM_masks.npz` (relative layout is preserved)."""
    rel = Path(image).relative_to(root)
    return Path(out_dir) / rel.with_name(f"{rel.stem}{SAM_OUTPUT_SUFFIX}")
