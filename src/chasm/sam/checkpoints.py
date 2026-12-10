"""Segment Anything (SAM) checkpoints: catalog, remote sizes, resumable download.

The bucket at `BASE_URL` does not allow directory listings, so the catalog is
scraped from the links in the official SAM README (`CATALOG_URL`); a built-in copy
(`FALLBACK_CHECKPOINTS`) is used if that can't be fetched. Sizes are read live
with HEAD requests.
This module has no CLI concerns; `chasm.commands.sam` wraps it.
"""

import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # httpx is imported where it is used: the pod's lean install has no httpx
    import httpx

log = logging.getLogger(__name__)

BASE_URL = "https://dl.fbaipublicfiles.com/segment_anything"
CATALOG_URL = "https://raw.githubusercontent.com/facebookresearch/segment-anything/main/README.md"
CHUNK_SIZE = 1024 * 1024
TIMEOUT_SECONDS = (30.0, 120.0)  # connect/other, read

ProgressCallback = Callable[[int], None]


class SamError(Exception):
    """Raised for unknown checkpoints or failed/incomplete downloads."""


@dataclass(frozen=True)
class Checkpoint:
    key: str  # short name used on the CLI, e.g. "vit_b"
    filename: str
    description: str

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.filename}"


FALLBACK_CHECKPOINTS: tuple[Checkpoint, ...] = (
    Checkpoint("vit_b", "sam_vit_b_01ec64.pth", "ViT-B SAM model"),
    Checkpoint("vit_l", "sam_vit_l_0b3195.pth", "ViT-L SAM model"),
    Checkpoint("vit_h", "sam_vit_h_4b8939.pth", "ViT-H SAM model"),
)
RECOMMENDATIONS: dict[str, str] = {
    "vit_b": "recommended for local machines",
    "vit_h": "recommended otherwise (GPU / cloud)",
}
_ORDER = {"vit_b": 0, "vit_l": 1, "vit_h": 2}  # smallest to largest; unknown keys last

# `[ViT-B SAM model.](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)`
_LINK_RE = re.compile(
    r"\[(?P<text>[^\]]*)\]\("
    + re.escape(BASE_URL)
    + r"/(?P<file>sam_(?P<key>\w+?)_[0-9a-f]+\.pth)\)"
)


def parse_catalog(readme: str) -> list[Checkpoint]:
    """Extract checkpoint links from the SAM README, smallest model first."""
    found: dict[str, Checkpoint] = {}
    for m in _LINK_RE.finditer(readme):
        found.setdefault(
            m["key"], Checkpoint(m["key"], m["file"], m["text"].strip().rstrip(".") or m["key"])
        )
    return sorted(found.values(), key=lambda c: (_ORDER.get(c.key, len(_ORDER)), c.key))


def fetch_catalog(client: "httpx.Client") -> list[Checkpoint]:
    """Checkpoints published in the SAM README; raises `SamError` if none can be found."""
    import httpx

    try:
        resp = client.get(CATALOG_URL)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise SamError(f"Could not fetch {CATALOG_URL}: {exc}") from exc
    catalog = parse_catalog(resp.text)
    if not catalog:
        raise SamError(f"No checkpoint links found at {CATALOG_URL}")
    return catalog


def find_checkpoint(name: str, catalog: Iterable[Checkpoint]) -> Checkpoint:
    """Look up by short key (`vit_b`, `b`, `vit-b`) or by file name."""
    catalog = list(catalog)
    norm = name.strip().lower().replace("-", "_")
    keys = {c.key for c in catalog}
    if norm not in keys and f"vit_{norm}" in keys:
        norm = f"vit_{norm}"
    for c in catalog:
        if norm in (c.key, c.filename.lower()):
            return c
    raise SamError(f"Unknown checkpoint {name!r}. Choose from: {', '.join(sorted(keys))}")


def make_client() -> "httpx.Client":
    import httpx

    timeout = httpx.Timeout(TIMEOUT_SECONDS[0], read=TIMEOUT_SECONDS[1])
    return httpx.Client(timeout=timeout, follow_redirects=True)


def remote_size(client: "httpx.Client", ckpt: Checkpoint) -> int | None:
    """Size in bytes from the server, or None if it couldn't be determined."""
    import httpx

    try:
        resp = client.head(ckpt.url)
        resp.raise_for_status()
        return int(resp.headers["content-length"])
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        log.warning("could not get size of %s: %s", ckpt.filename, exc)
        return None


def is_complete(path: Path, size: int) -> bool:
    return path.is_file() and path.stat().st_size == size


def download(
    client: "httpx.Client",
    ckpt: Checkpoint,
    dest_dir: Path,
    *,
    size: int,
    on_progress: ProgressCallback | None = None,
) -> Path:
    """Download `ckpt` into `dest_dir`, resuming from a `.part` file if one exists.

    `on_progress` receives the bytes already on disk once at the start (for resumed
    downloads), then each newly written chunk size. The final size is checked against `size`.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / ckpt.filename
    part = target.with_name(target.name + ".part")

    offset = part.stat().st_size if part.exists() else 0
    if offset > size:  # stale/corrupt partial
        part.unlink()
        offset = 0

    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with client.stream("GET", ckpt.url, headers=headers) as resp:
        if resp.status_code != 416:  # 416: nothing left to fetch
            resp.raise_for_status()
            if offset and resp.status_code != 206:
                log.info("server ignored range request for %s; restarting", ckpt.filename)
                offset = 0
            if on_progress and offset:
                on_progress(offset)
            with part.open("ab" if offset else "wb") as fh:
                for chunk in resp.iter_bytes(CHUNK_SIZE):
                    fh.write(chunk)
                    if on_progress:
                        on_progress(len(chunk))

    actual = part.stat().st_size
    if actual != size:
        if actual > size:
            part.unlink()
        raise SamError(
            f"Incomplete download of {ckpt.filename}: got {actual} of {size} bytes "
            "(re-run to resume)"
        )
    part.replace(target)
    return target


def infer_model_type(path: Path) -> str:
    """`sam_vit_h_4b8939.pth` -> `vit_h`. Raises `SamError` for unrecognised names."""
    m = re.fullmatch(r"sam_(vit_[a-z])_[0-9a-f]+\.pth", path.name)
    if not m:
        raise SamError(f"Can't infer the model type from {path.name!r}; pass --model-type")
    return m[1]


def find_local_checkpoint(directory: Path, name: str | None = None) -> Path:
    """Locate a downloaded checkpoint in `directory`.

    `name` is a path to a file, or a short key (`vit_b`, `b`) matched against local files.
    With no name, the directory must contain exactly one checkpoint.
    """
    if name and Path(name).is_file():
        return Path(name)
    found = sorted(directory.glob("sam_vit_*.pth")) if directory.is_dir() else []
    if name:
        key = name.strip().lower().replace("-", "_")
        key = key if key.startswith("vit_") else f"vit_{key}"
        found = [f for f in found if f.name.startswith(f"sam_{key}_")]
        if not found:
            raise SamError(f"No {key} checkpoint in {directory}. Run `chasm sam download {key}`.")
    elif not found:
        raise SamError(f"No checkpoints in {directory}. Run `chasm sam download`.")
    elif len(found) > 1:
        names = ", ".join(f.name for f in found)
        raise SamError(f"Several checkpoints in {directory} ({names}); choose with --checkpoint")
    return found[0]
