"""Lean entry point for SAM on a remote pod: `python -m chasm.sam.remote ...`.

The pod installs only what this needs (see the `remote-sam` extra in pyproject.toml) on top of
the image's own torch, so nothing here may import typer, rich, httpx, the CLI or the `commands`
package; `tests/test_remote_entry.py` enforces that by following the imports. It does the same
work as `chasm sam download` + `chasm sam process-swpc --year`, through the same code
(`chasm.data.names` file rules, `chasm.sam.segment`, atomic `save_npz`), so the files it writes
are named and formatted identically.

Everything goes to stdout as plain lines, which the pod's bootstrap tees into the job log.
Python 3.12 compatible on purpose (the pod image's Python may be older than the project's).
"""

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from chasm.sam import fetch
from chasm.sam.checkpoints import SamError
from chasm.sam.params import MaskParams
from chasm.sam.years import parse_year, year_dir


def say(message: str) -> None:
    print(message, flush=True)


def build_parser() -> argparse.ArgumentParser:
    defaults = MaskParams()
    p = argparse.ArgumentParser(prog="python -m chasm.sam.remote", description=__doc__)
    p.add_argument("--drawings", type=Path, required=True, help="folder that holds YYYY/ folders")
    p.add_argument("--year", required=True, help="four-digit year to process")
    p.add_argument("--out", type=Path, required=True, help="output folder (mirrors DRAWINGS)")
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--model-type", default="vit_h", choices=("vit_h", "vit_l", "vit_b"))
    p.add_argument("--limit", type=int, default=None, help="process at most N images")
    for name in ("points_per_side", "crop_n_layers", "crop_n_points_downscale_factor"):
        p.add_argument(f"--{name.replace('_', '-')}", type=int, default=getattr(defaults, name))
    for name in ("pred_iou_thresh", "stability_score_thresh"):
        p.add_argument(f"--{name.replace('_', '-')}", type=float, default=getattr(defaults, name))
    return p


def run(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
    started = time.monotonic()
    try:
        from chasm.sam import model, segment

        parse_year(args.year)
        folder = year_dir(args.drawings, args.year)
        params = MaskParams(
            points_per_side=args.points_per_side,
            pred_iou_thresh=args.pred_iou_thresh,
            stability_score_thresh=args.stability_score_thresh,
            crop_n_layers=args.crop_n_layers,
            crop_n_points_downscale_factor=args.crop_n_points_downscale_factor,
        )
        checkpoint = fetch.download_checkpoint(args.model_type, args.checkpoint_dir, say)
        images = segment.find_images(folder)
        todo, skipped = segment.plan(images, args.drawings, args.out, overwrite=False)
        if args.limit is not None:
            todo = todo[: args.limit]
        if not todo:
            say(f"{len(images)} image(s) in {folder}: nothing to do ({len(skipped)} done)")
            return 0
        device = model.resolve_device("auto")
        say(
            f"{len(images)} image(s) in {folder}: {len(todo)} to process, {len(skipped)} done; "
            f"{checkpoint.name} on {device} -> {args.out}"
        )
        config = segment.WorkerConfig(checkpoint, args.model_type, params)
        failed = 0
        last = time.monotonic()
        for i, result in enumerate(segment.run(todo, config, [device], workers=1), 1):
            now = time.monotonic()
            name = result.image.name
            if result.status == "failed":
                failed += 1
                say(f"[{i}/{len(todo)}] {name} FAILED {result.error} ({now - last:.1f}s)")
            else:
                say(f"[{i}/{len(todo)}] {name} {result.status} ({now - last:.1f}s)")
            last = now
    except (SamError, OSError) as exc:
        say(f"error: {exc}")
        return 1
    say(f"finished {len(todo) - failed} ok, {failed} failed in {time.monotonic() - started:.0f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run())
