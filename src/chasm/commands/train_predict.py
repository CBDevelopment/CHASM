"""`chasm train predict`: save a model's probability map for every day of a dataset.

Thin wrapper: the day list and the input checks come from `chasm.data` and `chasm.train.days`,
the model run and the atomic writes from `chasm.train.predict`. Registered by `train.py` right
after `eval`, whose `--predictions` option reads what this writes.
"""

import time
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

from chasm.commands import train as t
from chasm.data import dates as dates_mod
from chasm.data.errors import DataError
from chasm.data.sdo import SdoDataset
from chasm.ui import (
    JsonOpt,
    console_for,
    emit_json,
    fail,
    guard_output,
    out,
    safe_text,
    strip_control,
    warn,
)

DEFAULT_PREDICTIONS = Path("processed_data/predictions")


class PredictSplit(StrEnum):
    test = "test"
    train = "train"
    all = "all"


def _days(data_dir: Path, name: str, dates_file: Path | None, split: PredictSplit) -> list[str]:
    try:
        days = dates_mod.read_dates(
            dates_file if dates_file is not None else dates_mod.dates_file(data_dir, name)
        )
    except DataError as exc:
        raise fail(str(exc)) from exc
    train, test = dates_mod.split_by_month(days)
    return {PredictSplit.test: test, PredictSplit.train: train, PredictSplit.all: days}[split]


def predict(
    model: Annotated[
        Path,
        typer.Option(
            "--model",
            "-m",
            help="A published CHASM-SWPC .pt model, a checkpoint from `chasm train run` "
            "(final_model.pt), a safetensors folder, or a Hugging Face repo id such as "
            "chopbeck/chasm-swpc-1112.",
        ),
    ],
    out_dir: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            file_okay=False,
            help="Folder for the <YYYY-MM-DD>.npy probability maps. Default: "
            "processed_data/predictions/<model file name without .pt>. Never inside the data "
            "folder.",
        ),
    ] = None,
    dataset: Annotated[
        t.Variant,
        typer.Option(
            "--dataset", help="Dataset variant whose days to predict.", envvar="CHASM_TRAIN_DATASET"
        ),
    ] = t._DEFAULT_VARIANT,
    split: Annotated[
        PredictSplit,
        typer.Option("--split", help="test = Nov-Dec, train = Jan-Oct, all = every day."),
    ] = PredictSplit.test,
    dates: Annotated[
        Path | None,
        typer.Option(
            "--dates",
            dir_okay=False,
            exists=True,
            help="A file of YYYY-MM-DD lines to use instead of the dataset's date list "
            "(--split still applies).",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=1, help="Only N days, evenly spread over the list."),
    ] = None,
    batch_size: Annotated[
        int,
        typer.Option(
            "--batch-size",
            min=1,
            max=64,
            help="Days run through the model together.",
            envvar="CHASM_TRAIN_BATCH_SIZE",
        ),
    ] = 2,
    data_dir: t.DataDirOpt = Path("data"),
    extra_aia_dir: t.ExtraAiaOpt = None,
    cubes_dir: Annotated[
        Path,
        typer.Option(
            "--cubes-dir",
            file_okay=False,
            help="Cached input cubes (from `chasm prep sdo`); used for the days that have one, "
            "the rest is read from the FITS files.",
            envvar="CHASM_TRAIN_CUBES_DIR",
        ),
    ] = Path("processed_data/train_inputs/cubes"),
    device: Annotated[
        t.Device,
        typer.Option("--device", help="Where to run the model.", envvar="CHASM_TRAIN_DEVICE"),
    ] = t.Device.auto,
    force: Annotated[
        bool, typer.Option("--force", help="Recompute maps that already exist in --out.")
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", "-n", help="Check the days and show the plan; load no model."),
    ] = False,
    batch_stats: t.BatchStatsOpt = False,
    allow_skipped: Annotated[
        bool,
        typer.Option(
            "--allow-skipped",
            help="Exit 0 even when some days had no usable inputs (they are listed).",
        ),
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """Run a model on a dataset's days and save one probability map per day.

    Writes <out>/<YYYY-MM-DD>.npy (default <out>: processed_data/predictions/<model file stem>/;
    never into the data folder): float32, 512x512, the model's sigmoid output as is, in the
    orientation of the FITS maps (the format of the published predictions), so
    `chasm train eval --predictions OUT` scores them exactly as `--model` would. Inputs are built
    from the FITS maps as in training. Existing maps are kept unless --force; every file is
    written atomically, so a stopped run can simply be started again.

    Days with a raw 4096 px map (140 of the 1112 variant) are listed under `skipped`, get no
    map and make the exit code 1 unless --allow-skipped is given; convert them with
    `chasm prep sdo --raw` and pass the result as --extra-aia-dir.

    Exit code: 0 done, 1 days skipped or failed (or nothing could be predicted), 2 bad arguments.
    """
    from chasm import hf
    from chasm.train import days as days_mod

    if hf.repo_id_of(model) is None and not model.exists():
        raise fail(f"--model {model}: no such file or folder", 2)
    if out_dir is None:
        out_dir = DEFAULT_PREDICTIONS / model.stem
    guard_output("--out", out_dir, data_dir)
    name = str(dataset.value)
    all_days = _days(data_dir, name, dates, split)
    days = t._take(all_days, limit)
    if not days:
        raise fail(f"No {split.value} days to predict for {name}")

    sdo = SdoDataset(data_dir, extra_aia_dir or ())
    cubes = cubes_dir if cubes_dir.is_dir() else None
    usable: list[str] = []
    skipped: list[days_mod.SkippedDay] = []
    for day in days:
        problem = days_mod.check_day(sdo, day, cubes, need_mask=False)
        if problem is None:
            usable.append(day)
        else:
            skipped.append(problem)
    existing = [] if force else [d for d in usable if (out_dir / f"{d}.npy").is_file()]
    to_write = [d for d in usable if d not in set(existing)]

    data: dict[str, Any] = {
        "dryRun": dry_run,
        "dataset": name,
        "dataDir": str(data_dir),
        "split": split.value,
        "datesFile": str(dates) if dates is not None else None,
        "outDir": str(out_dir),
        "model": {"path": str(model), "device": None, "modelKind": None},
        "batchSize": batch_size,
        "force": force,
        "requestedDays": len(days),
        "usedDays": len(usable),
        "toWrite": len(to_write),
        "written": 0,
        "existing": len(existing),
        "skipped": [
            {"date": s.date, "reason": s.reason, "detail": strip_control(s.detail)} for s in skipped
        ],
        "failed": [],
        "seconds": None,
        "cubes": {"fromCache": 0, "fromFits": 0},
        "ok": not skipped,
    }
    con = console_for(json_out, out)
    failed: dict[str, str] = {}
    if not dry_run and to_write:
        started = time.monotonic()
        try:
            from chasm.train import compat, export
            from chasm.train import evaluate as ev
            from chasm.train import predict as predict_mod

            try:
                device_name = predict_mod.resolve_device(device.value)
                loaded, kind = export.load_model_any(t._resolve_model(model))
            except (ValueError, compat.ModelFileError) as exc:
                raise fail(str(exc)) from exc
            predictor = predict_mod.ModelPredictor(loaded, device_name, batch_stats)
            source = ev.DaySource(
                data_dir, predict=predictor, cubes_dir=cubes, extra_aia_dirs=extra_aia_dir or ()
            )
            data["model"].update(device=device_name, modelKind=kind)
            with t._eval_progress(con, "predict") as progress:
                task = progress.add_task("predict", total=len(days))
                progress.advance(task, len(days) - len(to_write))
                run = predict_mod.predict_days(
                    source.cube,
                    predictor,
                    to_write,
                    out_dir,
                    batch_size=batch_size,
                    force=True,  # the existing days were already left out of to_write
                    on_day=lambda _d: progress.advance(task),
                )
        except ImportError as exc:
            extra = "ml" if exc.name == "torch" else "train"
            raise fail(f"Missing dependencies ({exc.name}). Run: uv sync --extra {extra}") from exc
        failed = run.failed
        data.update(written=len(run.written), seconds=round(time.monotonic() - started, 2))
        data["cubes"] = {"fromCache": source.cubes_from_cache, "fromFits": source.cubes_from_fits}
    data["failed"] = [{"date": d, "error": strip_control(e)} for d, e in failed.items()]
    nothing = not dry_run and not existing and not data["written"]
    data["ok"] = not skipped and not failed and not nothing

    if json_out:
        emit_json(
            "train predict", data, [f"chasm train eval --predictions {out_dir} --dataset {name}"]
        )
    else:
        _print(con, data)
    if skipped:
        shown = ", ".join(s.date for s in skipped[:5])
        more = f" and {len(skipped) - 5} more" if len(skipped) > 5 else ""
        warn(
            f"{len(skipped)} of {len(days)} day(s) have no usable input ({shown}{more}): "
            f"{safe_text(skipped[0].detail or skipped[0].reason)}"
        )
    if failed:
        first = next(iter(failed))
        warn(f"{len(failed)} day(s) failed ({first}: {safe_text(failed[first])})")
    if nothing:
        raise fail("No day could be predicted")
    if failed or (skipped and not allow_skipped and not dry_run):
        raise typer.Exit(1)


def _print(con: Any, data: dict[str, Any]) -> None:
    head = "Would write" if data["dryRun"] else "Wrote"
    count = data["toWrite"] if data["dryRun"] else data["written"]
    con.print(
        f"{data['dataset']} {data['split']}: {data['requestedDays']} day(s) asked, "
        f"{data['usedDays']} with usable input, {len(data['skipped'])} skipped."
    )
    con.print(
        f"{head} {count} map(s) to {data['outDir']}; {data['existing']} already there"
        + ("." if data["force"] or not data["existing"] else " (kept; --force recomputes them).")
    )
    for s in data["skipped"][:10]:
        con.print(
            f"[dim]skip {s['date']} ({s['reason']}): {safe_text(s['detail'])}[/dim]",
            highlight=False,
        )
    if len(data["skipped"]) > 10:
        con.print(f"[dim]... and {len(data['skipped']) - 10} more skipped day(s)[/dim]")
    if data["written"] and not data["dryRun"]:
        con.print(
            f"Score them with: chasm train eval --predictions {data['outDir']} "
            f"--dataset {data['dataset']}"
        )
