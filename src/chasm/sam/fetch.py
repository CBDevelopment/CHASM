"""Download a SAM checkpoint with the standard library only (no httpx, typer or rich).

The remote pod installs the smallest set of packages that can run SAM, and an HTTP client is not
one of them, so `chasm.sam.remote` fetches its checkpoint here. It uses the same registry as
`chasm sam download` (`checkpoints.FALLBACK_CHECKPOINTS`), resumes a `.part` file, checks the size
against the server's (the number in a file name such as `sam_vit_h_4b8939.pth` is not a SHA-256
prefix, so there is no hash check), and reports progress through a callback so it can go to a
job log.
"""

import logging
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from chasm.sam.checkpoints import CHUNK_SIZE, Checkpoint, SamError, find_checkpoint
from chasm.sam.checkpoints import FALLBACK_CHECKPOINTS as REGISTRY

log = logging.getLogger(__name__)
TIMEOUT = 120.0
USER_AGENT = "chasm"

Say = Callable[[str], None]


def _open(url: str, headers: dict[str, str] | None = None, method: str = "GET") -> Any:
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, **(headers or {})}, method=method
    )
    return urllib.request.urlopen(request, timeout=TIMEOUT)


def remote_size(ckpt: Checkpoint) -> int:
    """The server's size for `ckpt` (HEAD request); `SamError` if it cannot be read."""
    try:
        with _open(ckpt.url, method="HEAD") as resp:
            return int(resp.headers["Content-Length"])
    except (OSError, KeyError, ValueError) as exc:
        raise SamError(f"Could not read the size of {ckpt.url}: {exc}") from exc


def download_checkpoint(model_type: str, dest_dir: Path, say: Say = print) -> Path:
    """Make sure the `model_type` checkpoint is in `dest_dir`; return its path.

    Skips the download when a file of the server's size is already there. Otherwise streams it
    (resuming a `.part`), logging a line about every 5 %.
    """
    ckpt = find_checkpoint(model_type, REGISTRY)
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / ckpt.filename
    size = remote_size(ckpt)
    if target.is_file() and target.stat().st_size == size:
        say(f"checkpoint {ckpt.filename} already present ({size / 1e6:.0f} MB)")
        return target
    part = target.with_name(target.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset > size:
        part.unlink()
        offset = 0
    say(f"downloading {ckpt.url} ({size / 1e6:.0f} MB, resuming at {offset / 1e6:.0f} MB)")
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    try:
        with _open(ckpt.url, headers) as resp:
            if offset and resp.status != 206:
                offset = 0  # the server ignored the Range header: start over
            done, step = offset, 0
            with part.open("ab" if offset else "wb") as fh:
                while chunk := resp.read(CHUNK_SIZE):
                    fh.write(chunk)
                    done += len(chunk)
                    if done * 20 // size > step:
                        step = done * 20 // size
                        say(f"  {done * 100 // size}% ({done / 1e6:.0f}/{size / 1e6:.0f} MB)")
    except urllib.error.HTTPError as exc:
        if exc.code != 416 or not offset:
            raise SamError(f"Download of {ckpt.filename} failed: {exc} (re-run to resume)") from exc
        # 416: the .part is already as long as the file (killed before the rename); check it below
    except OSError as exc:
        raise SamError(f"Download of {ckpt.filename} failed: {exc} (re-run to resume)") from exc
    actual = part.stat().st_size
    if actual != size:
        raise SamError(f"Incomplete download of {ckpt.filename}: {actual} of {size} bytes")
    part.replace(target)
    return target
