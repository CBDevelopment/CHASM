"""Downloading Zenodo files: resume, checksum verification, verified-marker cache."""

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path

import httpx

from chasm.zenodo.records import RecordFile, ZenodoError

log = logging.getLogger(__name__)

CHUNK_SIZE = 1024 * 1024

ProgressCallback = Callable[[int], None]


def file_checksum(path: Path, algorithm: str = "md5") -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def _verified_marker(path: Path) -> Path:
    return path.with_name(f".{path.name}.verified")


def _fingerprint(path: Path, rf: RecordFile) -> dict[str, object]:
    st = path.stat()
    return {"checksum": rf.checksum, "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def mark_verified(path: Path, rf: RecordFile) -> None:
    """Record that `path` passed its checksum, keyed on its current size and mtime."""
    _verified_marker(path).write_text(json.dumps(_fingerprint(path, rf)))


def is_complete(path: Path, rf: RecordFile, *, recheck: bool = False) -> bool:
    """True if `path` exists with the right size and checksum.

    The full checksum is only computed when the file is new to us or has changed
    since it was last verified (size/mtime differ), or when `recheck` is set.
    """
    if not path.is_file() or path.stat().st_size != rf.size:
        return False
    marker = _verified_marker(path)
    if not recheck and marker.is_file():
        try:
            if json.loads(marker.read_text()) == _fingerprint(path, rf):
                return True
        except (ValueError, OSError):
            pass  # unreadable marker: fall through to a full check
    if file_checksum(path, rf.algorithm) != rf.digest:
        marker.unlink(missing_ok=True)
        return False
    mark_verified(path, rf)
    return True


def download_file(
    client: httpx.Client,
    rf: RecordFile,
    dest_dir: Path,
    *,
    on_progress: ProgressCallback | None = None,
    verify: bool = True,
) -> Path:
    """Download `rf` into `dest_dir`, resuming from a `.part` file if one exists.

    `on_progress` receives the number of bytes already on disk once at the start
    (for resumed downloads), then each newly written chunk size.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / rf.key
    part = target.with_name(target.name + ".part")

    offset = part.stat().st_size if part.exists() else 0
    if offset > rf.size:  # stale/corrupt partial
        part.unlink()
        offset = 0

    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with client.stream("GET", rf.url, headers=headers) as resp:
        if resp.status_code == 416:  # nothing left to fetch
            pass
        else:
            resp.raise_for_status()
            if offset and resp.status_code != 206:
                log.info("server ignored range request for %s; restarting", rf.key)
                offset = 0
            if on_progress and offset:
                on_progress(offset)
            with part.open("ab" if offset else "wb") as fh:
                for chunk in resp.iter_bytes(CHUNK_SIZE):
                    fh.write(chunk)
                    if on_progress:
                        on_progress(len(chunk))

    if verify:
        actual = file_checksum(part, rf.algorithm)
        if actual != rf.digest:
            part.unlink()
            raise ZenodoError(
                f"Checksum mismatch for {rf.key}: expected {rf.digest}, got {actual} "
                "(partial file removed; re-run to retry)"
            )
    part.replace(target)
    if verify:
        mark_verified(target, rf)
    return target
