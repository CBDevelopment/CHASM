"""Extracting downloaded archives into their own folders, with idempotency markers."""

import shutil
import tarfile
import zipfile
from pathlib import Path

from chasm.zenodo.records import RecordFile, ZenodoError

ARCHIVE_SUFFIXES = (".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".tar", ".zip")
# Bump when the extraction layout changes, so older extractions are redone.
_MARKER_VERSION = "2"


def _marker(archive: Path) -> Path:
    return archive.with_name(f".{archive.name}.extracted")


def _marker_text(rf: RecordFile) -> str:
    return f"v{_MARKER_VERSION} {rf.checksum}"


def archive_stem(archive: Path) -> str:
    """`aia.tar.gz` -> `aia`."""
    name = archive.name
    for suffix in ARCHIVE_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return archive.stem


def extract_dir(archive: Path) -> Path:
    """Where `archive`'s contents end up: a sibling folder named after it."""
    return archive.with_name(archive_stem(archive))


def is_extracted(archive: Path, rf: RecordFile) -> bool:
    """True if this exact archive version was already extracted with the current layout."""
    marker = _marker(archive)
    return (
        marker.is_file()
        and marker.read_text().strip() == _marker_text(rf)
        and extract_dir(archive).is_dir()
    )


def extract(archive: Path, rf: RecordFile | None = None) -> Path:
    """Extract a .tar(.gz/.bz2/.xz) or .zip archive into its own folder next to it.

    `data/aia.tar.gz` is extracted to `data/aia/`, so archives with overlapping paths
    (e.g. several with `2017/` at the top) never mix. If the archive wraps everything in a
    single folder with the same name (`tool_selections/...`), that level is dropped rather
    than giving `tool_selections/tool_selections/`. Extraction happens in a temporary
    folder that is only moved into place once complete; an existing target is replaced.

    If `rf` is given, records a marker so `is_extracted` can skip it next time.
    Returns the target folder.
    """
    target = extract_dir(archive)
    staging = archive.with_name(f".{target.name}.extracting")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        # Test tar first: a tar whose last member is a .npz ends with a zip end-of-central-directory
        # record, so `is_zipfile` calls it a zip and would unpack only that one inner file.
        if tarfile.is_tarfile(archive):
            with tarfile.open(archive) as tf:
                tf.extractall(staging, filter="data")  # blocks path traversal / unsafe members
        elif zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(staging)
        else:
            raise ZenodoError(f"{archive.name} is not a recognised archive")

        root = staging
        entries = list(staging.iterdir())
        if (
            len(entries) == 1
            and entries[0].is_dir()
            and entries[0].name.lower() == target.name.lower()
        ):
            root = entries[0]

        if target.exists():
            shutil.rmtree(target)
        root.replace(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    if rf is not None:
        _marker(archive).write_text(_marker_text(rf))
    return target


def is_archive(path: Path) -> bool:
    return path.name.endswith(ARCHIVE_SUFFIXES)
