"""Build the Parquet `days` table (and the dataset card) for `datasets.load_dataset`.

    uv run python tools/hf/build_parquet.py --fixed-dir processed_data/aia_fixed

One row per day of the 1407 variant: the eight maps as float32 (8, 512, 512) in physical units,
the mask (flipped to the orientation of the maps), observation times, solar radius, and the
annotation summary. Rows are written in shards of `--shard-days` days with zstd compression, to
`<out>/parquet/days/{train,test}-NNNNN-of-NNNNN.parquet`, plus `<out>/README.md`. Reads `./data`
only; raw 4096 px maps are read from `--fixed-dir` instead.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Array2D, Array3D, Dataset, Features, List, Value

import cards
from chasm.data import dates as dates_mod
from chasm.data.errors import DataError
from chasm.data.fitsheader import read_observation_time
from chasm.data.guard import ensure_outside_data
from chasm.data.sdo import WAVELENGTHS, SdoDataset, read_fits, read_solar_scale
from chasm.data.selections import read_selection_summary
from chasm.data.swpc import ToolSelectionStore

SIZE = 512
FEATURES = Features(
    {
        "date": Value("string"),
        "year": Value("int32"),
        "split": Value("string"),
        "in_971": Value("bool"),
        "in_1112": Value("bool"),
        "in_1407": Value("bool"),
        "maps": Array3D(shape=(len(WAVELENGTHS), SIZE, SIZE), dtype="float32"),
        "mask": Array2D(shape=(SIZE, SIZE), dtype="uint8"),
        "obs_time": List(Value("string")),
        "rsun_obs": Value("float32"),
        "rsun_px": Value("float32"),
        "quality": Value("string"),
        "sam_detected": Value("int32"),
        "true_chs": Value("int32"),
    }
)


def row(
    day: str,
    sdo: SdoDataset,
    split: str,
    members: dict[str, set[str]],
    selections: dict[str, Path],
) -> dict[str, Any]:
    maps = np.stack([read_fits(sdo.aia_path(day, wl)) for wl in WAVELENGTHS])
    if maps.shape != (len(WAVELENGTHS), SIZE, SIZE):
        raise DataError(f"{day}: maps have shape {maps.shape}, expected 512 px maps")
    scale = read_solar_scale(sdo.aia_path(day, 193))
    summary = read_selection_summary(selections[day]) if day in selections else None
    return {
        "date": day,
        "year": int(day[:4]),
        "split": split,
        "in_971": day in members["971"],
        "in_1112": day in members["1112"],
        "in_1407": True,
        "maps": maps,
        "mask": sdo.read_label(day).astype(np.uint8),
        "obs_time": [
            read_observation_time(sdo.aia_path(day, wl)).isoformat() for wl in WAVELENGTHS
        ],
        "rsun_obs": float(scale.rsun_obs),
        "rsun_px": float(scale.rsun_px),
        "quality": summary.quality if summary else "",
        "sam_detected": summary.sam_detected if summary else -1,
        "true_chs": summary.true_chs if summary else -1,
    }


def _shards(days: Sequence[str], size: int) -> list[list[str]]:
    return [list(days[i : i + size]) for i in range(0, len(days), size)] or [[]]


def build(
    data_dir: Path,
    out_dir: Path,
    *,
    extra_aia_dirs: Sequence[Path] = (),
    limit: int | None = None,
    shard_days: int = 32,
) -> dict[str, int]:
    """Write the shards; return the day counts of the three variants."""
    ensure_outside_data(out_dir, data_dir)
    members = {
        v: set(dates_mod.read_dates(dates_mod.dates_file(data_dir, v))) for v in dates_mod.DATASETS
    }
    days = sorted(members["1407"])
    if limit is not None:
        days = days[:limit]
    train, test = dates_mod.split_by_month(days)
    sdo = SdoDataset(data_dir, extra_aia_dirs=tuple(extra_aia_dirs))
    selections = ToolSelectionStore(data_dir / "tool_selections").files()
    target = out_dir / "parquet" / "days"
    target.mkdir(parents=True, exist_ok=True)
    for split, split_days in (("train", train), ("test", test)):
        shards = _shards(split_days, shard_days)
        for i, shard in enumerate(shards):
            if not shard:
                continue
            columns: dict[str, list[Any]] = {name: [] for name in FEATURES}
            for day in shard:
                for key, value in row(day, sdo, split, members, selections).items():
                    columns[key].append(value)
            name = f"{split}-{i:05d}-of-{len(shards):05d}.parquet"
            Dataset.from_dict(columns, features=FEATURES).to_parquet(target / name, batch_size=4)
    return {v: len(m) for v, m in members.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--fixed-dir", type=Path, default=Path("processed_data/aia_fixed"))
    parser.add_argument("--out", type=Path, default=Path("processed_data/hf/dataset"))
    parser.add_argument("--limit", type=int, help="only the first N days (a trial run)")
    parser.add_argument("--shard-days", type=int, default=32)
    args = parser.parse_args(argv)
    extra = [args.fixed_dir] if args.fixed_dir.is_dir() else []
    try:
        counts = build(
            args.data_dir,
            args.out,
            extra_aia_dirs=extra,
            limit=args.limit,
            shard_days=args.shard_days,
        )
    except (DataError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = args.out.parent / "stage_report.json"
    replaced = len(json.loads(report.read_text("utf-8"))["replaced"]) if report.is_file() else 0
    (args.out / "README.md").write_text(
        cards.dataset_card(counts, with_parquet=True, replaced=replaced), "utf-8"
    )
    print(f"wrote {args.out / 'parquet' / 'days'} and README.md ({counts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
