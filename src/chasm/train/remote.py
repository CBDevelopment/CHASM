"""Lean entry point for training on a remote pod: `python -m chasm.train.remote ...`.

The pod installs only what this needs (the `remote-train` extra: numpy and astropy) on top of the
image's own torch, so nothing here may import typer, rich, httpx, the CLI or the `commands`
package; `tests/test_train_remote.py` enforces that by following the imports. It trains through
the same code as `chasm train run` (`chasm.train.trainer`), on the day list the client uploaded.

Layout on the volume (paths come from the command line, see `chasm.compute.remote_train`):

    --run-dir  runs/<job id>/            stage checkpoint (latest only), run.json; lives outside the
                                         job folder so `chasm job download` does not fetch it
    --out      jobs/<job id>/outputs/    final_model.pt, run.json, history.json, done.json

Restart rules (Runpod restarts a container whose command exited, and a pod may be interrupted):
a finished run (done marker and final model present) is never retrained, a run with a stage
checkpoint resumes from it, and only fully written files are ever moved into `--out`.
Everything goes to stdout as plain lines, which the pod's bootstrap tees into the job log.
Python 3.12 compatible on purpose (the pod image's Python may be older than the project's).
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chasm.data import dates as dates_mod
from chasm.data.errors import DataError
from chasm.train.params import TrainParams

FORMAT = "chasm-train-remote"
DONE_FILE = "done.json"
HISTORY_FILE = "history.json"
RUN_FILE = "run.json"
FINAL_FILE = "final_model.pt"
ITERATION_LOG_EVERY = 100


def say(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m chasm.train.remote", description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True, help="folder with aia/ and the masks")
    p.add_argument("--days-file", type=Path, required=True, help="the training days, one per line")
    p.add_argument("--dataset", required=True, choices=dates_mod.DATASETS)
    p.add_argument("--job-id", required=True)
    p.add_argument("--run-dir", type=Path, required=True, help="checkpoints (survives a restart)")
    p.add_argument("--out", type=Path, required=True, help="where the results are handed back")
    p.add_argument("--extra-aia-dir", type=Path, action="append", default=[])
    p.add_argument("--max-resolution", type=int, default=512)
    p.add_argument("--limit", type=int, default=None, help="recorded only: the days file rules")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--decayed-param-group-lr", action="store_true")
    return p


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_days(path: Path) -> list[str]:
    """The days to train on (the same reader and validation as the date lists)."""
    return dates_mod.read_dates(path)


def write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".part")
    try:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def copy_atomic(src: Path, dest: Path) -> None:
    """Copy `src` to `dest` through a `.part` file, so `dest` is never half written."""
    tmp = dest.with_name(dest.name + ".part")
    try:
        shutil.copyfile(src, tmp)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def is_finished(run_dir: Path, out: Path) -> bool:
    """The done marker and the handed-back model both exist: nothing left to do."""
    return (run_dir / DONE_FILE).is_file() and (out / FINAL_FILE).is_file()


def finalize(run_dir: Path, out: Path, job_id: str, dataset: str, seconds: float | None) -> Path:
    """Move the trained model into `out`, write its manifest and the done marker.

    Order matters for restarts: the model arrives first, then `out/done.json` (with the model's
    hash, which `chasm train import` checks), then the marker in `run_dir`, then the stage
    checkpoints are deleted. A crash in between re-enters here through a resume and repeats
    only the steps that are missing.
    """
    from chasm.train import compat

    final = run_dir / FINAL_FILE
    checkpoint = compat.load_checkpoint(final, map_location="cpu")  # refuse a model that won't load
    run_doc = json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    staged = out / (FINAL_FILE + ".part")
    shutil.move(str(final), staged)  # a rename on the volume; no second 268 MB copy
    staged.replace(out / FINAL_FILE)
    delivered = out / FINAL_FILE
    write_json_atomic(out / RUN_FILE, run_doc)
    write_json_atomic(out / HISTORY_FILE, run_doc.get("stages", []))
    manifest = {
        "format": FORMAT,
        "version": 1,
        "jobId": job_id,
        "dataset": dataset,
        "finalModel": {
            "file": FINAL_FILE,
            "bytes": delivered.stat().st_size,
            "sha256": sha256_file(delivered),
        },
        "modelParameters": run_doc.get("modelParameters"),
        "maxResolution": checkpoint.params.max_resolution,
        "stages": len(run_doc.get("stages", [])),
        "days": len(run_doc.get("days", {}).get("used", [])),
        "seed": run_doc.get("seed"),
        "seedFixed": run_doc.get("seedFixed"),
        "seconds": seconds,
        "finishedAt": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_json_atomic(out / DONE_FILE, manifest)
    write_json_atomic(run_dir / DONE_FILE, manifest)
    for old in run_dir.glob("ch_*_model.pt"):
        old.unlink(missing_ok=True)
    return delivered


def run(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Everything a library caches goes to the container disk, never the network volume.
    for var, path in (("XDG_CACHE_HOME", "/tmp/.cache"), ("TORCH_HOME", "/tmp/torch")):
        os.environ.setdefault(var, path)
    run_dir: Path = args.run_dir
    out: Path = args.out
    started = time.monotonic()
    if is_finished(run_dir, out):
        say(
            f"{args.job_id}: already finished ({FINAL_FILE} and the done marker are there); "
            "not retraining"
        )
        return 0
    try:
        days = read_days(args.days_file)
        if not days:
            say(f"error: {args.days_file} lists no days")
            return 1
        params = replace(
            TrainParams().truncated(args.max_resolution),
            seed=args.seed,
            legacy_param_group_lr=not args.decayed_param_group_lr,
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        if not (run_dir / FINAL_FILE).is_file():
            code = train(args, params, days, run_dir)
            if code:
                return code
        else:
            say(f"{FINAL_FILE} already trained in {run_dir}; finishing the hand-over")
        seconds = time.monotonic() - started
        delivered = finalize(run_dir, out, args.job_id, args.dataset, seconds)
    except (DataError, OSError, ValueError) as exc:
        say(f"error: {exc}")
        return 1
    except ImportError as exc:
        say(f"error: missing dependency ({exc.name}); the install step did not provide it")
        return 1
    say(
        f"finished in {time.monotonic() - started:.0f}s: {delivered} "
        f"({delivered.stat().st_size} bytes)"
    )
    return 0


def train(args: argparse.Namespace, params: TrainParams, days: list[str], run_dir: Path) -> int:
    """Train (or resume) into `run_dir`. Returns 0, or 1 after saying why it could not."""
    import torch

    from chasm.data.sdo import SdoDataset
    from chasm.train import trainer as trainer_mod
    from chasm.train.days import DayStore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        say("warning: no CUDA device found; training on the CPU will be very slow")
    resume = any(run_dir.glob("ch_*_model.pt"))
    sdo = SdoDataset(args.data_dir, list(args.extra_aia_dir))
    runner = trainer_mod.Trainer(
        params,
        DayStore(sdo, None),
        days,
        run_dir,
        device=device,
        workers=0,
        run_info={
            "dataset": args.dataset,
            "split": "train",
            "dataDir": str(args.data_dir),
            "extraAiaDirs": [str(p) for p in args.extra_aia_dir],
            "limit": args.limit,
            "remote": {"jobId": args.job_id, "device": device},
            "days": {"candidates": len(days)},
        },
    )
    say(
        f"{args.job_id}: {len(days)} day(s) of {args.dataset}, up to {params.max_resolution} px, "
        f"device {device}, torch {torch.__version__}, "
        f"{'resuming' if resume else 'starting'} in {run_dir}"
    )
    runner.progress = _logger(len(days))
    try:
        result = runner.run(resume=resume)
    except trainer_mod.TrainingError as exc:
        say(f"error: {exc}")
        return 1
    for stage in runner.skipped:
        say(f"skipped {stage.date}: {stage.reason} {stage.detail}")
    say(
        f"trained {len(result.stages)} stage(s) this run in {result.seconds:.0f}s "
        f"(seed {result.seed}{'' if result.seed_fixed else ', not fixed'})"
    )
    return 0


def _logger(n_days: int) -> Any:
    """A progress callback that prints a line per stage, per epoch and every few iterations."""
    warmed = 0

    def log(event: Any) -> None:
        nonlocal warmed
        kind = event.kind
        if kind == "warm":
            warmed += 1
            if warmed in (1, n_days) or warmed % 100 == 0:
                say(f"read day {warmed}/{n_days} ({event.message})")
        elif kind == "stage_start":
            stage = event.stage
            say(
                f"stage {stage.index} {stage.resolution}px {'fade-in' if stage.fade else 'fixed'}: "
                f"{event.epochs} epoch(s) x {event.iterations} iteration(s)"
            )
        elif kind == "iteration":
            if event.iteration % ITERATION_LOG_EVERY == 0:
                say(
                    f"  epoch {event.epoch}/{event.epochs} it {event.iteration}/{event.iterations} "
                    f"loss {event.loss:.4f}"
                )
        elif kind == "epoch":
            say(f"  epoch {event.epoch}/{event.epochs} loss {event.loss:.4f}")
        elif kind == "stage_end":
            say(f"stage {event.stage.index} done; checkpoint saved")

    return log


if __name__ == "__main__":
    sys.exit(run())
