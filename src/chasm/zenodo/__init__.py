"""Zenodo record access: list files, download with resume + checksum, extract archives.

This package has no CLI concerns; `chasm.commands.zenodo` wraps it.
"""

from chasm.zenodo.download import (
    CHUNK_SIZE,
    ProgressCallback,
    download_file,
    file_checksum,
    is_complete,
    mark_verified,
)
from chasm.zenodo.extract import (
    ARCHIVE_SUFFIXES,
    archive_stem,
    extract,
    extract_dir,
    is_archive,
    is_extracted,
)
from chasm.zenodo.records import (
    API_BASE,
    DEFAULT_RECORD,
    TIMEOUT,
    Record,
    RecordFile,
    ZenodoError,
    fetch_record,
    make_client,
    select_files,
)

__all__ = [
    "API_BASE",
    "ARCHIVE_SUFFIXES",
    "CHUNK_SIZE",
    "DEFAULT_RECORD",
    "TIMEOUT",
    "ProgressCallback",
    "Record",
    "RecordFile",
    "ZenodoError",
    "archive_stem",
    "download_file",
    "extract",
    "extract_dir",
    "fetch_record",
    "file_checksum",
    "is_archive",
    "is_complete",
    "is_extracted",
    "make_client",
    "mark_verified",
    "select_files",
]
