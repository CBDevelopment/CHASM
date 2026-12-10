"""Safe reading and atomic writing of the `.npz` files in the published CHASM-SWPC data.

The published SAM-mask and annotation files store pickled Python objects (dicts, lists of dicts)
inside object-dtype arrays. `np.load(allow_pickle=True)` would execute arbitrary code from a
malicious file, so object members are read with a pickle allowlist that only admits numpy array
reconstruction and plain containers. Anything else raises `UnsafePickleError` before it runs.
"""

import io
import logging
import pickle
import zipfile
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib import format as npf

from chasm.data.errors import DataError, UnsafePickleError

__all__ = [
    "DataError",
    "UnsafePickleError",
    "iter_npz",
    "load_npy",
    "load_npz",
    "save_npy",
    "save_npz",
]

log = logging.getLogger(__name__)

_ALLOWED: frozenset[tuple[str, str]] = frozenset(
    {("numpy", "ndarray"), ("numpy", "dtype"), ("collections", "OrderedDict")}
    | {("builtins", n) for n in ("list", "dict", "tuple", "set")}
    | {
        (f"numpy.{pkg}.{mod}", fn)
        for pkg in ("core", "_core")
        for mod, fns in (
            ("multiarray", ("_reconstruct", "scalar")),
            ("numeric", ("_frombuffer",)),
        )
        for fn in fns
    }
)


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise UnsafePickleError(f"Refusing to load pickle: blocked global {module}.{name}")


def _read_member(zf: zipfile.ZipFile, member: str) -> Any:
    raw = zf.read(member)
    buf = io.BytesIO(raw)
    try:
        major, minor = npf.read_magic(buf)
        reader = (
            npf.read_array_header_1_0 if (major, minor) == (1, 0) else npf.read_array_header_2_0
        )
        _shape, _fortran, dtype = reader(buf)
        if dtype.hasobject:
            return _RestrictedUnpickler(buf).load()
        return np.load(io.BytesIO(raw), allow_pickle=False)
    except UnsafePickleError:
        raise
    except Exception as exc:
        raise DataError(f"Cannot read member {member!r}: {exc}") from exc


def _unwrap(value: Any) -> Any:
    if isinstance(value, np.ndarray) and value.dtype == object and value.shape == ():
        return value.item()
    return value


def iter_npz(
    path: str | Path,
    sort_key: Callable[[str], Any] | None = None,
    only: Collection[str] | None = None,
) -> Iterator[tuple[str, Any]]:
    """Yield `(member name without .npy, value)` one member at a time.

    Use this for large files (each SAM mask is ~8 Mpx) so only one member is decoded at once.
    `sort_key` orders members by their archive name. `only` names the members to decode (the
    others are never read, so a file's small flags can be had without its masks). Same unwrapping
    and errors as `load_npz`.
    """
    path = Path(path)
    try:
        with zipfile.ZipFile(path) as zf:
            members = sorted(zf.namelist(), key=sort_key) if sort_key else zf.namelist()
            for member in members:
                key = member[:-4] if member.endswith(".npy") else member
                if only is not None and key not in only:
                    continue
                yield key, _unwrap(_read_member(zf, member))
    except (OSError, zipfile.BadZipFile) as exc:
        raise DataError(f"Cannot open {path}: {exc}") from exc


def load_npz(path: str | Path) -> dict[str, Any]:
    """Load every member of an `.npz` into a dict keyed by member name (without `.npy`).

    0-d object arrays (how a pickled dict is stored) are unwrapped to the object itself.
    Raises `UnsafePickleError` for a pickle outside the allowlist, `DataError` for an unreadable
    or malformed file.
    """
    return dict(iter_npz(path))


def save_npz(path: str | Path, **arrays: Any) -> Path:
    """Write a compressed `.npz` atomically (`.part` file, then replace). Creates folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def save_npy(path: str | Path, array: Any) -> Path:
    """Write one plain (never pickled) array as `.npy` atomically. Creates folders."""
    path = Path(path)
    arr = np.asarray(array)
    if arr.dtype == object:
        raise DataError(f"{path.name}: refusing to write an object array")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        with tmp.open("wb") as fh:
            np.save(fh, arr)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_npy(path: str | Path) -> Any:
    """Read one plain `.npy` array; refuses pickled content. Raises `DataError`."""
    path = Path(path)
    try:
        return np.load(io.BytesIO(path.read_bytes()), allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise DataError(f"Cannot read {path.name}: {type(exc).__name__}") from exc
