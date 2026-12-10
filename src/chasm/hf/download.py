"""Plan and run a download of the release from Hugging Face into a folder.

`plan` lists each source's files and marks those already present: a plain file with the right
size, or an archive that was already unpacked (its folder exists and its marker matches). `run`
downloads what is missing, unpacks each `.tar` into a folder of the same name (like
`chasm zenodo download`) and deletes the archive. The library resumes partial files and checks
hashes itself.
"""

import tarfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from chasm.hf.hub import Hub, HubError, HubFile, matching
from chasm.hf.repo import Source
from chasm.zenodo import RecordFile, ZenodoError, extract, is_extracted
from chasm.zenodo.extract import extract_dir

ARCHIVE_SUFFIX = ".tar"


@dataclass(frozen=True)
class PlannedFile:
    source: Source
    file: HubFile
    present: bool

    @property
    def local(self) -> str:
        """Path relative to the out folder."""
        prefix = f"{self.source.subdir}/" if self.source.subdir else ""
        return prefix + self.file.path

    @property
    def is_archive(self) -> bool:
        return self.file.path.endswith(ARCHIVE_SUFFIX)

    def record(self) -> RecordFile:
        """The stand-in record that `chasm.zenodo.extract` keys its marker on (name and size)."""
        return RecordFile(self.local, self.file.size, f"size:{self.file.size}", "")


@dataclass
class Plan:
    revision: str | None
    files: list[PlannedFile] = field(default_factory=list)
    out: Path = Path()

    @property
    def replacing(self) -> list[str]:
        """Folders that exist but did not come from this download; unpacking replaces them."""
        return sorted(
            extract_dir(self.out / f.local).name
            for f in self.pending
            if f.is_archive and extract_dir(self.out / f.local).exists()
        )

    @property
    def pending(self) -> list[PlannedFile]:
        return [f for f in self.files if not f.present]

    @property
    def pending_bytes(self) -> int:
        return sum(f.file.size for f in self.pending)

    @property
    def total_bytes(self) -> int:
        return sum(f.file.size for f in self.files)


def _present(out: Path, planned: PlannedFile) -> bool:
    path = out / planned.local
    if planned.is_archive:
        return is_extracted(path, planned.record())
    return path.is_file() and path.stat().st_size == planned.file.size


def plan(hub: Hub, sources: list[Source], out: Path, revision: str | None = None) -> Plan:
    """Which files the sources hold, and which of them `out` already has."""
    result = Plan(revision, out=out)
    for source in sources:
        listed = hub.list_files(source.repo_id, source.repo_type, revision)
        found = matching(listed, source.patterns)
        if not found:
            raise FileNotFoundError(
                f"{source.repo_id} has no file matching {', '.join(source.patterns)}"
            )
        for file in sorted(found, key=lambda f: f.path):
            planned = PlannedFile(source, file, False)
            result.files.append(PlannedFile(source, file, _present(out, planned)))
    return result


def _unpack(out: Path, planned: PlannedFile) -> None:
    archive = out / planned.local
    try:
        extract(archive, planned.record())
    except (ZenodoError, OSError, tarfile.TarError) as exc:
        raise HubError(f"Cannot unpack {planned.file.path}: {type(exc).__name__}: {exc}") from exc
    archive.unlink(missing_ok=True)  # the folder is the copy that matters; free the disk


def run(
    hub: Hub,
    sources: list[Source],
    out: Path,
    revision: str | None = None,
    on_source: Callable[[Source], None] | None = None,
) -> list[PlannedFile]:
    """Download what is missing and unpack archives; return the files still absent afterwards
    (empty means complete)."""
    pending = plan(hub, sources, out, revision).pending
    for source in sources:
        mine = [p for p in pending if p.source == source]
        if not mine:
            continue
        if on_source:
            on_source(source)
        target = out / source.subdir if source.subdir else out
        hub.download(
            source.repo_id,
            source.repo_type,
            revision,
            tuple(p.file.path for p in mine),
            target,
        )
        for planned in mine:
            if planned.is_archive:
                _unpack(out, planned)
    return plan(hub, sources, out, revision).pending
