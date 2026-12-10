"""Bring SAM masks produced on a remote GPU into the local `processed_data/sam_masks` folder.

Domain layer (no typer/rich). The caller has already pulled the job's `outputs/` folder to a
temporary directory; this validates every mask file with the shared reader (so a corrupt or
hostile `.npz` is reported and never run) and moves the good ones into place:

    <outputs>/2017/a-SAM_masks.npz  ->  <dest>/2017/a-SAM_masks.npz

which is the layout `chasm gui --sam-masks <dest>` reads. Nothing already in `dest` is
overwritten unless `force` is set; an identical file is left alone.
"""

import filecmp
from dataclasses import dataclass, field
from pathlib import Path

from chasm.data import names
from chasm.data.errors import DataError
from chasm.data.swpc import check_sam_mask_file


@dataclass
class ImportReport:
    dest: Path
    year: str | None
    found: int = 0  # mask files in the job's outputs (for the requested year)
    other_years: int = 0  # mask files skipped because they are for another year
    masks: int = 0  # total masks inside the valid files
    imported: list[str] = field(default_factory=list)  # new files, relative to dest
    unchanged: list[str] = field(default_factory=list)  # identical file already in dest
    replaced: list[str] = field(default_factory=list)  # different file overwritten (--force)
    conflicts: list[str] = field(default_factory=list)  # different file kept (no --force)
    unreadable: list[tuple[str, str]] = field(default_factory=list)  # (file, why)
    missing: list[str] | None = None  # drawings with no mask file; None = drawings not checked

    @property
    def ok(self) -> bool:
        """Everything found is now in `dest` (or was already), and nothing was unreadable."""
        return not self.unreadable and not self.conflicts and self.found > 0


def _replace_file(src: Path, target: Path) -> None:
    """Copy `src` to `target` so readers never see a partial file (copy to .part, then rename).

    `src` is in a temp folder, usually on another drive, so a plain rename could not be atomic.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        part.write_bytes(src.read_bytes())
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def _year_of(rel: Path) -> str | None:
    return rel.parts[0] if len(rel.parts) > 1 else None


def import_outputs(
    outputs: Path,
    dest: Path,
    *,
    year: str | None = None,
    force: bool = False,
    drawings: Path | None = None,
) -> ImportReport:
    """Validate and move the mask files under `outputs` into `dest`.

    With `year`, only `outputs/<year>/...` is imported. With `drawings` (the local drawings
    folder), the report lists the drawings of that year that still have no mask file in `dest`.
    """
    report = ImportReport(dest=dest, year=year)
    if not outputs.is_dir():
        return report
    for src in sorted(p for p in outputs.rglob("*") if p.is_file() and names.is_sam_output(p)):
        rel = src.relative_to(outputs)
        if year is not None and _year_of(rel) != year:
            report.other_years += 1
            continue
        report.found += 1
        rel_text = rel.as_posix()
        try:
            report.masks += check_sam_mask_file(src)
        except DataError as exc:  # includes UnsafePickleError
            report.unreadable.append((rel_text, str(exc)))
            continue
        target = dest / rel
        if not target.exists():
            _replace_file(src, target)
            report.imported.append(rel_text)
        elif filecmp.cmp(src, target, shallow=False):
            report.unchanged.append(rel_text)
        elif force:
            _replace_file(src, target)
            report.replaced.append(rel_text)
        else:
            report.conflicts.append(rel_text)
    if drawings is not None and drawings.is_dir():
        report.missing = _missing(drawings, dest, year)
    return report


def _missing(drawings: Path, dest: Path, year: str | None) -> list[str]:
    root = drawings / year if year else drawings
    if not root.is_dir():
        return []
    return [
        image.relative_to(drawings).as_posix()
        for image in names.find_images(root)
        if not names.sam_output_path(image, drawings, dest).is_file()
    ]
