"""`chasm train run --remote` and `chasm train import`: train on a Runpod GPU, bring the model home.

Thin wrapper over `chasm.compute.remote_train` (what to upload, whether it fits, what the pod
runs), `chasm.train.remote` (the pod's entry point) and `chasm.train.importer` (validation). The
launch itself is `job.launch_job`, the same path as `sam process-swpc --remote`: price and worst
case, killswitch, confirmation, audit record, then uploads (the `prepare` hook), then the pod
that deletes itself when the command ends or `--max-hours` runs out. Nothing here builds a second
way to start a machine.

`--dry-run` never contacts Runpod: it plans from local files, prices the GPU from a conservative
offline table, and assumes what is on the volume (a real launch measures it, read-only).
"""

import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.table import Table

from chasm.compute import ComputeError, JobState, remote_common, remote_train
from chasm.compute.base import VolumeInspector
from chasm.compute.jobs import OUTPUT_DIR, new_job_id, valid_job_id
from chasm.train import importer
from chasm.ui import (
    JsonOpt,
    console_for,
    download_progress,
    emit_json,
    error,
    fail,
    guard_output,
    human_size,
    safe_text,
    strip_control,
)
from chasm.ui import out as console

VOLUME_GB_ENV = "CHASM_RUNPOD_VOLUME_GB"
StageRows = Callable[[int], list[dict[str, Any]]]
StageTable = Callable[[list[dict[str, Any]], str], Table]


@dataclass
class RemoteRun:
    """Everything `train run --remote` was asked for (the wrapper in train.py fills it in)."""

    dataset: str
    data_dir: Path
    extra_aia: list[Path]
    limit: int | None
    max_resolution: int
    seed: int | None
    legacy_lr: bool
    gpus: list[str] | None
    max_hours: float | None
    yes: bool
    dry_run: bool
    wait_for_job: bool
    project: Path | None
    provider: str | None
    volume_gb: int | None
    json_out: bool
    stage_rows: StageRows
    stage_table: StageTable


def _env_gpus() -> list[str]:
    from chasm.commands import job as job_cmd

    raw = os.environ.get(job_cmd.DEFAULT_GPUS_ENV, "")
    return [g.strip() for g in raw.split(",") if g.strip()]


def _fit_data(fit: remote_train.VolumeFit) -> dict[str, Any]:
    return {
        "measured": fit.measured,
        "capacityBytes": fit.capacity_bytes,
        "usedBytes": fit.used_bytes,
        "freeBytes": fit.free_bytes,
        "neededBytes": fit.needed_bytes,
        "uploadBytes": fit.upload_bytes,
        "runBytes": fit.run_bytes,
        "marginBytes": fit.margin_bytes,
        "fits": fit.fits,
    }


def _upload_data(plan: remote_train.TrainPlan, objects: dict[str, int] | None) -> dict[str, Any]:
    todo, have = plan.split_by_volume(objects or {})
    return {
        "files": len(plan.items),
        "sizeBytes": plan.total_bytes,
        "toUploadFiles": len(todo),
        "toUploadBytes": sum(i.size for i in todo),
        "alreadyThereFiles": len(have),
        "alreadyThereBytes": sum(i.size for i in have),
        "byKind": plan.bytes_by_kind(),
        "extraOverlay": plan.extra_overlay,
        "daysFile": plan.days_key,
    }


def _days_data(plan: remote_train.TrainPlan) -> dict[str, Any]:
    reasons = {
        r: sum(1 for s in plan.skipped if s.reason == r) for r in ("raw", "missing", "unreadable")
    }
    return {
        "candidates": plan.candidates,
        "used": len(plan.days),
        "skipped": len(plan.skipped),
        "skippedByReason": reasons,
    }


def _estimate(req: RemoteRun, price: float | None) -> dict[str, Any]:
    full = req.max_resolution == 512 and req.limit is None
    if not full:
        return {
            "gpuHours": [],
            "cost": [],
            "note": "A shortened run (--limit or --max-resolution): expected to end well before "
            "--max-hours; the cap is the only bound that is certain.",
        }
    lo, hi = remote_train.ESTIMATE_GPU_HOURS
    return {
        "gpuHours": [lo, hi],
        "cost": [round(lo * price, 2), round(hi * price, 2)] if price is not None else [],
        "note": "From FLOP counts, not a GPU measurement (docs/training-data-findings.md "
        "section 8); measure a smoke run first. The worst case is price x --max-hours.",
    }


def _extra_plan(
    req: RemoteRun,
    plan: remote_train.TrainPlan,
    rows: list[dict[str, Any]],
    fit: remote_train.VolumeFit,
    objects: dict[str, int] | None,
    price: float | None,
    price_source: str,
) -> dict[str, Any]:
    return {
        "dataset": req.dataset,
        "maxResolution": req.max_resolution,
        "seed": req.seed,
        "limit": req.limit,
        "priceSource": price_source,
        "days": _days_data(plan),
        "stages": [
            {k: r[k] for k in ("index", "resolution", "fade", "batch", "epochs", "iterations")}
            for r in rows
        ],
        "upload": _upload_data(plan, objects),
        "volumeFit": _fit_data(fit),
        "estimate": _estimate(req, price),
    }


def _gb(n: float) -> str:
    return f"{n / 1e9:.2f} GB"


def _print_plan(
    con: Any,
    req: RemoteRun,
    plan: remote_train.TrainPlan,
    rows: list[dict[str, Any]],
    fit: remote_train.VolumeFit,
    objects: dict[str, int] | None,
) -> None:
    con.print(req.stage_table(rows, f"{req.dataset} train split: {len(plan.days)} day(s)"))
    reasons = _days_data(plan)["skippedByReason"]
    con.print(
        f"Days: {len(plan.days)} used of {plan.candidates} candidates; skipped "
        f"{len(plan.skipped)} (raw {reasons['raw']}, missing {reasons['missing']}, "
        f"unreadable {reasons['unreadable']})."
    )
    up = _upload_data(plan, objects)
    table = Table(title="Upload plan (only what this run reads)", show_edge=False)
    for col in ("what", "files", "size"):
        table.add_column(col, justify="left" if col == "what" else "right")
    counts, sizes = plan.count_by_kind(), plan.bytes_by_kind()
    names = {
        "fits": "AIA/HMI maps (8 per day)",
        "extra-fits": "converted maps (--extra-aia-dir)",
        "mask": "masks",
        "days": "day list",
    }
    for kind in ("fits", "extra-fits", "mask", "days"):
        if kind in counts:
            table.add_row(names[kind], str(counts[kind]), human_size(sizes[kind]))
    table.add_row("total", str(up["files"]), human_size(up["sizeBytes"]))
    con.print(table)
    if fit.measured:
        con.print(
            f"On the volume already (same name and size, skipped): {up['alreadyThereFiles']} "
            f"file(s), {human_size(up['alreadyThereBytes'])}. To upload: {up['toUploadFiles']} "
            f"file(s), {human_size(up['toUploadBytes'])}."
        )
    else:
        con.print(
            "Dry run: nothing is read from the volume, so every file counts as new here; a real "
            "launch skips what is already there (same name and size)."
        )
    free = fit.free_bytes
    where = "measured on the volume" if fit.measured else "assumed: a dry run asks Runpod nothing"
    cap = "?" if fit.capacity_bytes is None else _gb(fit.capacity_bytes)
    con.print(
        f"Volume ({where}): {cap} total, {_gb(fit.used_bytes)} used, "
        f"{'?' if free is None else _gb(free)} free. This run needs {_gb(fit.needed_bytes)}: "
        f"{_gb(fit.upload_bytes)} data + {_gb(fit.run_bytes)} checkpoints and final model + "
        f"{_gb(fit.margin_bytes)} margin -> "
        + ("[green]fits[/green]" if fit.fits else "[red]DOES NOT FIT[/red]")
    )


def _print_job_table(
    con: Any,
    job_id: str,
    command: tuple[str, ...],
    gpus: list[str],
    max_hours: float,
    price: float,
    known: bool,
    est: dict[str, Any],
    volume_id: str,
    datacenter: str,
) -> None:
    table = Table(show_header=False, title="Job (dry run: nothing is launched)")
    price_note = "offline table" if known else f"{gpus[0]} is not in the offline table: top price"
    rows = [
        ("job id", job_id + " (a fresh id is drawn each time)"),
        ("command", safe_text(" ".join(command))),
        ("GPU (in order)", safe_text("1 x " + ", ".join(gpus))),
        (
            "volume",
            safe_text(f"{volume_id or '(CHASM_RUNPOD_VOLUME_ID unset)'} ({datacenter or '?'})"),
        ),
        ("price", f"${price:.2f}/hr ({price_note}; conservative, not a quote)"),
        ("worst case", f"up to ${price * max_hours:.2f} ({max_hours:g} h x ${price:.2f}/hr)"),
    ]
    if est["gpuHours"]:
        rows.append(
            (
                "estimate",
                f"{est['gpuHours'][0]:g}-{est['gpuHours'][1]:g} GPU-hours, about "
                f"${est['cost'][0]:.2f}-${est['cost'][1]:.2f} (an estimate, see docs)",
            )
        )
    for label, value in rows:
        table.add_row(label, value)
    con.print(table)


def _guess_gpu_list(req: RemoteRun) -> list[str]:
    return req.gpus or _env_gpus() or [remote_train.DEFAULT_GPU]


def run_remote(req: RemoteRun) -> None:
    """`train run --remote`: plan, show, check the volume, then (unless --dry-run) launch."""
    from chasm.commands import job as job_cmd

    if req.max_hours is None:
        raise fail(
            "--remote needs --max-hours (or CHASM_GPU_MAX_HOURS): the hard limit that stops a "
            f"stuck job from billing. A smoke run: --max-hours {remote_train.SMOKE_MAX_HOURS:g} "
            "--limit 16 --max-resolution 64. The full 1112 schedule is estimated at "
            f"{remote_train.ESTIMATE_GPU_HOURS[0]:g}-{remote_train.ESTIMATE_GPU_HOURS[1]:g} "
            f"GPU-hours: --max-hours {remote_train.FULL_MAX_HOURS:g}.",
            2,
        )
    try:
        plan = remote_train.plan_training_upload(
            req.data_dir, req.dataset, limit=req.limit, extra_aia_dirs=req.extra_aia
        )
    except ComputeError as exc:
        raise fail(str(exc)) from exc
    except ImportError as exc:
        raise fail(f"Missing dependencies ({exc.name}). Run: uv sync --extra train") from exc
    job_id = new_job_id("train")
    command = remote_train.pod_command(
        plan,
        job_id,
        max_resolution=req.max_resolution,
        seed=req.seed,
        legacy_lr=req.legacy_lr,
    )
    rows = req.stage_rows(len(plan.days))
    con = console_for(req.json_out, console)
    if req.dry_run:
        _dry_run(req, plan, rows, job_id, command, con)
        return
    _launch(req, plan, rows, job_id, command, con, job_cmd)


def _dry_run(
    req: RemoteRun,
    plan: remote_train.TrainPlan,
    rows: list[dict[str, Any]],
    job_id: str,
    command: tuple[str, ...],
    con: Any,
) -> None:
    """Everything a launch would do, computed offline. Raises Exit(1) if it would not fit."""
    from chasm.compute.runpod import config as runpod_config  # constants only; no network

    gpus = _guess_gpu_list(req)
    assert req.max_hours is not None
    prices = [remote_train.default_price(g) for g in gpus]
    price = max(p for p, _ in prices)
    known = all(k for _, k in prices)
    capacity = req.volume_gb or int(
        os.environ.get(VOLUME_GB_ENV, "") or remote_train.ASSUMED_VOLUME_GB
    )
    objects = dict(remote_train.ASSUMED_VOLUME_OBJECTS)
    # the contents are assumed: their bytes count as used space, none of it reusable by the plan
    fit = remote_train.check_volume_fit(plan, objects, capacity, measured=False)
    volume_id = os.environ.get(runpod_config.ENV_VOLUME_ID, "").strip()
    datacenter = os.environ.get(runpod_config.ENV_DATACENTER, "").strip()
    extra = _extra_plan(req, plan, rows, fit, None, price, "offline-table")
    data: dict[str, Any] = {
        "dryRun": True,
        "launched": False,
        "jobId": job_id,
        "podId": None,
        "command": [strip_control(c) for c in command],
        "gpuTypes": [strip_control(g) for g in gpus],
        "gpuCount": 1,
        "cloud": "SECURE",
        "volume": {"id": volume_id, "datacenter": datacenter, "mountPath": "/workspace"},
        "maxHours": req.max_hours,
        "pricePerHour": {"min": min(p for p, _ in prices), "max": price},
        "worstCaseCost": price * req.max_hours,
        "hourlyCost": None,
        "wait": None,
        "wheel": None,
        **extra,
    }
    if req.json_out:
        emit_json("train run", data, _dry_run_steps(req))
    else:
        _print_plan(con, req, plan, rows, fit, None)
        _print_job_table(
            con,
            job_id,
            command,
            gpus,
            req.max_hours,
            price,
            known,
            extra["estimate"],
            volume_id,
            datacenter,
        )
        con.print(
            "Install on the pod: the chasm wheel built from this checkout (extra remote-train: "
            "numpy, astropy) on the image's own torch; nothing is built in a dry run."
        )
        con.print(
            "[dim]Dry run: nothing was uploaded, built or launched; Runpod was not contacted.[/dim]"
        )
    if not fit.fits:
        message = remote_train.refusal_message(fit, plan, datacenter=datacenter or "EU-RO-1")
        raise fail(message)


def _dry_run_steps(req: RemoteRun) -> list[str]:
    flags = f"--dataset {req.dataset} --remote --max-hours {req.max_hours:g}"
    if req.limit is not None:
        flags += f" --limit {req.limit}"
    if req.max_resolution != 512:
        flags += f" --max-resolution {req.max_resolution}"
    return [f"chasm train run {flags} --yes"]


def _launch(
    req: RemoteRun,
    plan: remote_train.TrainPlan,
    rows: list[dict[str, Any]],
    job_id: str,
    command: tuple[str, ...],
    con: Any,
    job_cmd: Any,
) -> None:
    from chasm.commands import runpod as runpod_cmd

    assert req.max_hours is not None
    backend = job_cmd.get_backend(req.provider)
    probe: object = backend  # isinstance below must not narrow `backend` itself
    if not isinstance(probe, remote_common.Uploader) or not isinstance(probe, VolumeInspector):
        raise fail(
            f"Provider {backend.name!r} can't upload data or report its volume yet, so "
            "--remote can't check that the run fits."
        )
    uploader: remote_common.Uploader = probe
    inspector: VolumeInspector = probe
    try:
        gpus = req.gpus or _env_gpus()
        offers = list(backend.gpu_offers(cloud="SECURE", availability=True))
        if not gpus:
            proposal = remote_train.propose_gpu(offers, backend.config.datacenter)
            if proposal is None:
                raise fail(
                    f"No {remote_train.GPU_MIN_GB}-{remote_train.GPU_MAX_GB} GB GPU is in stock "
                    f"in {backend.config.datacenter}. Pick one with --gpu "
                    "(see `chasm runpod gpus`)."
                )
            gpus = [proposal]
            con.print(f"GPU: {proposal} (cheapest 24 GB class in stock; override with --gpu)")
        objects = dict(inspector.volume_objects())
        capacity = req.volume_gb or inspector.volume_capacity_gb()
    except ComputeError as exc:
        raise fail(str(exc)) from exc
    fit = remote_train.check_volume_fit(plan, objects, capacity, measured=True)
    prices = [o.price for o in offers if o.id in gpus and o.price]
    price = max(prices) if prices else remote_train.default_price(gpus[0])[0]
    extra = _extra_plan(req, plan, rows, fit, objects, price, "live-catalog")
    _print_plan(con, req, plan, rows, fit, objects)
    if not fit.fits:
        if req.json_out:
            emit_json("train run", {"dryRun": False, "launched": False, **extra}, [])
        raise fail(remote_train.refusal_message(fit, plan, datacenter=backend.config.datacenter))

    with runpod_cmd.built_wheel(req.project, con, describe=remote_train.describe_wheel) as wheel:
        spec = remote_train.make_spec(
            backend.config.volume_ref(),
            command,
            gpus,
            requirement=wheel.requirement,
            max_hours=req.max_hours,
            job_id=job_id,
        )

        def prepare() -> None:
            """Copy what the volume lacks and chasm itself (after the audit record)."""
            with download_progress(con) as progress, tempfile.TemporaryDirectory() as scratch:
                task = progress.add_task("Uploading", total=plan.total_bytes)
                remote_train.upload_plan(
                    uploader,
                    plan,
                    objects,
                    on_progress=partial(progress.advance, task),
                    scratch=Path(scratch),
                )
            status = remote_common.ship_wheel(uploader, wheel)
            con.print(f"[dim]chasm wheel {wheel.sha8}: {status}[/dim]")

        est = extra["estimate"]
        rows_out = [
            ("job id", job_id),
            (
                "days",
                f"{len(plan.days)} of {plan.candidates} train-split days, "
                f"up to {req.max_resolution} px",
            ),
            (
                "upload",
                f"{extra['upload']['toUploadFiles']} file(s), "
                f"{human_size(extra['upload']['toUploadBytes'])} "
                f"({extra['upload']['alreadyThereFiles']} already on the volume)",
            ),
            (
                "volume fit",
                f"needs {_gb(fit.needed_bytes)}, {_gb(fit.free_bytes or 0)} free",
            ),
            ("chasm", safe_text(f"{wheel.path.name} ({human_size(wheel.size)}) -> {wheel.key}")),
        ]
        if est["gpuHours"]:
            rows_out.append(
                (
                    "estimate",
                    f"{est['gpuHours'][0]:g}-{est['gpuHours'][1]:g} GPU-hours "
                    "(an estimate; the worst case below is the bound)",
                )
            )
        job_cmd.launch_job(
            backend,
            spec,
            gpus,
            yes=req.yes,
            dry_run=False,
            wait_for_job=req.wait_for_job,
            wait_timeout=None,
            poll_interval=20.0,
            json_out=req.json_out,
            command="train run",
            extra_plan={**extra, "wheel": runpod_cmd.wheel_data(wheel, "pending")},
            extra_rows=rows_out,
            prepare=prepare,
            next_steps=lambda jid: [
                f"chasm job wait {jid}",
                f"chasm train import {jid} --out processed_data/train_runs/{jid}",
                f"chasm job logs {jid}",
            ],
            confirm_prompt=(
                f"Upload {_gb(extra['upload']['toUploadBytes'])} and launch this training job "
                f"(at most {req.max_hours:g} h)?"
            ),
        )


# ---------------------------------------------------------------------------------- import


def import_model(
    job_id: Annotated[str, typer.Argument(help="The training job's id (printed by --remote).")],
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            file_okay=False,
            help="Folder for the model and run files (default processed_data/train_runs/JOB).",
        ),
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite a different file already in --out.")
    ] = False,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            help="Compute provider the job ran on (default: $CHASM_PROVIDER, else runpod).",
            show_default=False,
        ),
    ] = None,
    json_out: JsonOpt = False,
) -> None:
    """Fetch a finished remote training run into --out, checking every file first.

    Brings back final_model.pt, run.json, history.json (per stage) and done.json. The model must
    have the size and sha256 the pod recorded, load as a chasm checkpoint, carry the parameters
    and parameter count run.json states, and the run must have completed every stage; otherwise
    nothing is written. Files go in atomically (the model last); a different file already in
    --out is kept unless --force. The job's files stay on the volume.

    Exit code: 0 imported (or already identical), 1 the job did not succeed, its files are
    missing, corrupt or inconsistent, or --out has different files, 2 bad arguments or unknown
    job.
    """
    from chasm.commands import job as job_cmd

    if not valid_job_id(job_id):
        raise fail(f"Not a valid job id: {job_id!r} (see `chasm job list`)", 2)
    dest = out or Path("processed_data") / "train_runs" / job_id
    guard_output("--out", dest)
    backend = job_cmd.get_backend(provider)
    con = console_for(json_out, console)
    try:
        state = backend.status(job_id)
    except ComputeError as exc:
        raise fail(str(exc)) from exc
    if state.state is JobState.UNKNOWN:
        raise fail(f"{job_id}: {state.detail or 'unknown job'} (see `chasm job list`)", 2)
    data: dict[str, Any] = {
        "jobId": strip_control(job_id),
        "dest": str(dest.resolve()),
        "ok": False,
        "problems": [],
        "dataset": None,
        "finalModel": None,
        "maxResolution": None,
        "stages": None,
        "days": None,
        "seed": None,
        "seedFixed": None,
        "seconds": None,
        "written": [],
        "unchanged": [],
        "replaced": [],
        "conflicts": [],
    }
    if state.state is not JobState.SUCCEEDED:
        data["problems"] = [
            f"the job is {state.state.value}, not succeeded: there is no finished model to import "
            "(`chasm job status`, `chasm job logs`)"
        ]
        _finish_import(data, json_out, [f"chasm job status {strip_control(job_id)}"])
        return
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise fail("Missing ML dependencies (torch). Run: uv sync --extra ml") from exc
    with tempfile.TemporaryDirectory(prefix="chasm-train-import-") as tmp:
        try:
            with con.status("Downloading..."):
                backend.pull(job_id, Path(tmp))
        except (ComputeError, OSError) as exc:
            raise fail(str(exc)) from exc
        try:
            checked = importer.validate(Path(tmp) / job_id / OUTPUT_DIR, job_id)
        except importer.TrainImportError as exc:
            data["problems"] = [strip_control(str(exc))]
            _finish_import(data, json_out, [f"chasm job logs {strip_control(job_id)}"])
            return
        report = importer.install(checked, dest, force=force)
    data.update(
        dataset=strip_control(checked.dataset),
        finalModel={
            "path": str((dest / importer.FINAL_FILE).resolve()),
            "sizeBytes": checked.size,
            "sha256": checked.sha256,
            "parameters": checked.parameters,
        },
        maxResolution=checked.max_resolution,
        stages=checked.stages,
        days=checked.days,
        seed=checked.seed,
        seedFixed=checked.seed_fixed,
        seconds=checked.seconds,
        written=report.written,
        unchanged=report.unchanged,
        replaced=report.replaced,
        conflicts=report.conflicts,
        ok=report.ok,
    )
    if report.conflicts:
        data["problems"] = [
            f"{', '.join(report.conflicts)} in {dest} differ from the job's files; kept "
            "(use --force to overwrite)"
        ]
    model = dest / importer.FINAL_FILE
    steps = [f"chasm train eval --model {model} --dataset {checked.dataset or '1112'}"]
    _finish_import(data, json_out, steps)


def _finish_import(data: dict[str, Any], json_out: bool, steps: list[str]) -> None:
    """Print the result (JSON or text) and exit 1 when the import did not succeed."""
    if json_out:
        emit_json("train import", data, steps if data["ok"] else steps[:1])
    elif data["ok"]:
        final = data["finalModel"]
        console.print(
            f"[green]Imported {safe_text(data['jobId'])}[/green]: {len(data['written'])} written, "
            f"{len(data['unchanged'])} already there"
            + (f", {len(data['replaced'])} replaced" if data["replaced"] else "")
            + f" -> {safe_text(data['dest'])}"
        )
        console.print(
            f"Model: {final['parameters']:,} parameters, {human_size(final['sizeBytes'])}, "
            f"sha256 {final['sha256'][:12]}..., {data['stages']} stage(s) on "
            f"{data['days']} day(s).",
            highlight=False,
        )
        console.print(f"Next: {steps[0]}", markup=False, highlight=False)
    if not data["ok"]:
        for problem in data["problems"]:
            error(problem)
        raise typer.Exit(1)
