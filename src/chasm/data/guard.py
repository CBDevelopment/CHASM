"""The one rule that protects the Zenodo download: nothing is ever written into it.

Only `chasm zenodo download` writes into the data folder (default `./data`). Every other
command that writes a file calls `ensure_outside_data` first. No typer or rich here: the
command layer turns `WriteIntoDataError` into a usage error (see `chasm.ui.guard_output`).
"""

import os
from pathlib import Path

DEFAULT_DATA_DIR = Path("data")


class WriteIntoDataError(ValueError):
    """An output path lies in a data folder; `.data_dir` is the folder it would have hit."""

    def __init__(self, path: Path, data_dir: Path) -> None:
        self.path = path
        self.data_dir = data_dir
        super().__init__(f"{path} is inside the data folder {data_dir}, which is never written")


def _key(path: Path) -> tuple[str, ...]:
    """Resolved parts, compared case-insensitively on Windows (works for paths not yet made)."""
    resolved = path.expanduser().resolve()
    return tuple(os.path.normcase(part) for part in resolved.parts)


def is_inside(path: Path, folder: Path) -> bool:
    """Whether `path` is `folder` or lies under it, after resolving links and `..`."""
    inner, outer = _key(path), _key(folder)
    return inner[: len(outer)] == outer


def ensure_outside_data(path: Path, *data_dirs: Path) -> None:
    """Raise `WriteIntoDataError` when `path` equals or lies inside one of `data_dirs`.

    `path` need not exist yet. `./data` is always checked as well as the given folders.
    """
    for folder in (*data_dirs, DEFAULT_DATA_DIR):
        if is_inside(path, folder):
            raise WriteIntoDataError(path, folder)
