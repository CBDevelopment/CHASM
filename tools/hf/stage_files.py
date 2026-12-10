"""Pack the Zenodo-layout data into the archives published on the Hugging Face dataset repo.

Reads `./data` (never writes it) and writes into the staging folder, next to the dates files:
`aia.tar`, `drawings.tar`, `tool_selections.tar`, `sam_masks.tar`, `chasm_swpc_1407_input_masks.tar`
and `chasm_swpc_model_predictions.tar`. Each holds its Zenodo folder's contents at the top level,
so `chasm hf download` unpacks it into `data/<name>/` and every command works as with Zenodo.
(One file per map would be 21,000 files; the Hub rate-limits that many requests.) Left out: the
Zenodo tarballs, `.extracted` markers, `runtime.png` and the pickled `.pt` models (models go to
their own repos). The 4096 px raw maps are replaced by their 512 px conversions from
`--fixed-dir` (the output of `chasm prep sdo --raw`).

    uv run python tools/hf/stage_files.py --fixed-dir processed_data/aia_fixed
"""

import argparse
import json
import shutil
import sys
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

from chasm.data.errors import DataError
from chasm.data.guard import WriteIntoDataError, ensure_outside_data
from chasm.data.sdo import read_fits_shape
from chasm.hf.repo import ARCHIVES

FOLDERS = {
    "aia": "aia",
    "masks": "chasm_swpc_1407_input_masks",
    "drawings": "drawings",
    "selections": "tool_selections",
    "sam-masks": "sam_masks",
    "predictions": "chasm_swpc_model_predictions",
}
SKIP_NAMES = frozenset({".extracted", ".verified", "runtime.png", ".DS_Store", "Thumbs.db"})
SKIP_SUFFIXES = (".tar.gz", ".part", ".extracting")
# Prepared 512 px maps are tile-compressed (about 250 KB); anything over this is worth opening
# to see whether it is a raw 4096 px map.
CHECK_ABOVE_BYTES = 1_500_000
FRAME = 512


@dataclass
class StageReport:
    files: int = 0
    bytes: int = 0
    archives: dict[str, int] = field(default_factory=dict)  # archive name -> files inside
    replaced: list[str] = field(default_factory=list)  # raw maps swapped for their conversion
    missing: list[str] = field(default_factory=list)  # raw maps with no conversion available

    def as_json(self) -> dict[str, object]:
        return {
            "files": self.files,
            "bytes": self.bytes,
            "archives": self.archives,
            "replaced": sorted(self.replaced),
            "missing": sorted(self.missing),
        }


def _skipped(path: Path) -> bool:
    return path.name in SKIP_NAMES or path.name.endswith(SKIP_SUFFIXES)


def _is_raw_map(path: Path) -> bool:
    if path.suffix != ".fits" or path.stat().st_size <= CHECK_ABOVE_BYTES:
        return False
    try:
        return read_fits_shape(path)[1] != FRAME
    except DataError:
        return False


def _plain(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def stage(
    data_dir: Path,
    out_dir: Path,
    fixed_dir: Path | None = None,
    *,
    allow_missing: bool = False,
) -> StageReport:
    """Write the archives and copy the dates files; raises `FileNotFoundError` for raw maps
    without a conversion unless `allow_missing` (those maps are then left out)."""
    ensure_outside_data(out_dir, data_dir)
    report = StageReport()
    out_dir.mkdir(parents=True, exist_ok=True)
    for dates in sorted(data_dir.glob("chasm_swpc_*_dates.txt")):
        (out_dir / dates.name).unlink(missing_ok=True)  # may be a link to the original
        shutil.copy2(dates, out_dir / dates.name)
    for group, folder in FOLDERS.items():
        root = data_dir / folder
        if not root.is_dir():
            raise FileNotFoundError(f"{root} is missing")
        name = ARCHIVES[group]
        old_tree = out_dir / folder  # a tree from an earlier version of this tool
        if old_tree.is_dir():
            shutil.rmtree(old_tree)
        tmp = out_dir / f"{name}.part"
        count = 0
        try:
            with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tar:
                for path in sorted(p for p in root.rglob("*") if p.is_file() and not _skipped(p)):
                    rel = path.relative_to(root).as_posix()
                    source = path
                    if group == "aia" and _is_raw_map(path):
                        key = f"aia/{rel}"
                        fixed = None if fixed_dir is None else fixed_dir / key
                        if fixed is None or not fixed.is_file() or _is_raw_map(fixed):
                            report.missing.append(key)
                            continue
                        report.replaced.append(key)
                        source = fixed
                    tar.add(source, arcname=rel, recursive=False, filter=_plain)
                    count += 1
                    report.bytes += source.stat().st_size
            tmp.replace(out_dir / name)
        finally:
            tmp.unlink(missing_ok=True)
        report.archives[name] = count
        report.files += count
    if report.missing and not allow_missing:
        names = ", ".join(sorted(report.missing)[:5])
        raise FileNotFoundError(
            f"{len(report.missing)} raw 4096 px map(s) have no 512 px conversion in "
            f"{fixed_dir} (first: {names}); run `chasm prep sdo --raw`"
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--fixed-dir", type=Path, default=Path("processed_data/aia_fixed"))
    parser.add_argument("--out", type=Path, default=Path("processed_data/hf/dataset"))
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = stage(
            args.data_dir,
            args.out,
            args.fixed_dir,
            allow_missing=args.allow_missing,
        )
    except (WriteIntoDataError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    (args.out.parent / "stage_report.json").write_text(
        json.dumps(report.as_json(), indent=2) + "\n", "utf-8"
    )
    print(
        f"packed {report.files} files ({report.bytes / 1e9:.2f} GB) into "
        f"{len(report.archives)} archives in {args.out}; {len(report.replaced)} raw maps replaced"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
