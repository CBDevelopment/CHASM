"""Zenodo record metadata: the API client, file listing and selection."""

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatch

import httpx

log = logging.getLogger(__name__)

API_BASE = "https://zenodo.org/api"
DEFAULT_RECORD = "21636135"  # CHASM-SWPC dataset
TIMEOUT = httpx.Timeout(30.0, read=120.0)


class ZenodoError(Exception):
    """Raised for API failures, missing files, or checksum mismatches."""


@dataclass(frozen=True)
class RecordFile:
    key: str
    size: int
    checksum: str  # e.g. "md5:abc123..."
    url: str

    @property
    def algorithm(self) -> str:
        return self.checksum.partition(":")[0]

    @property
    def digest(self) -> str:
        return self.checksum.partition(":")[2]


@dataclass(frozen=True)
class Record:
    id: str
    title: str
    files: list[RecordFile]


def make_client() -> httpx.Client:
    return httpx.Client(timeout=TIMEOUT, follow_redirects=True)


def fetch_record(client: httpx.Client, record_id: str) -> Record:
    resp = client.get(f"{API_BASE}/records/{record_id}")
    if resp.status_code == 404:
        raise ZenodoError(f"Record {record_id} not found")
    resp.raise_for_status()
    data = resp.json()
    files = [
        RecordFile(
            key=f["key"],
            size=f["size"],
            checksum=f["checksum"],
            url=f["links"]["self"],
        )
        for f in data.get("files", [])
    ]
    return Record(id=str(data["id"]), title=data["metadata"]["title"], files=files)


def select_files(files: Iterable[RecordFile], patterns: Iterable[str]) -> list[RecordFile]:
    """Return files whose key matches any glob pattern. Errors on patterns matching nothing."""
    files = list(files)
    patterns = list(patterns)
    selected: list[RecordFile] = []
    for pattern in patterns:
        matches = [f for f in files if fnmatch(f.key, pattern)]
        if not matches:
            available = ", ".join(f.key for f in files)
            raise ZenodoError(f"No file matches {pattern!r}. Available: {available}")
        selected.extend(m for m in matches if m not in selected)
    return selected
