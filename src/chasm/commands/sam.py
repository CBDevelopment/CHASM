"""`chasm sam` — list and download Segment Anything checkpoints."""

import sys
import tempfile
from functools import partial
from pathlib import Path
from typing import Annotated, Any

import httpx
import questionary
import typer
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from chasm import sam
from chasm.sam import years as sam_years
from chasm.sam.params import MaskParams
from chasm.ui import (
    JsonOpt,
    console_for,
    download_progress,
    emit_json,
    error,
    fail,
    guard_output,
    help_when_bare,
    human_size,
    safe_text,
    strip_control,
    warn,
)
from chasm.ui import out as _out

console = _out

app = typer.Typer(help="List and download Segment Anything checkpoints.")


@app.callback(invoke_without_command=True)
def _group(ctx: typer.Context) -> None:
    help_when_bare(ctx)


def _load_catalog(client: httpx.Client) -> list[sam.Checkpoint]:
    """Scrape the live catalog, falling back to the built-in list if that fails."""
    try:
        return sam.fetch_catalog(client)
    except sam.SamError as exc:
        warn(f"{exc}; using built-in list.")
        return list(sam.FALLBACK_CHECKPOINTS)


def _label(ckpt: sam.Checkpoint, size: int | None) -> str:
    parts = [ckpt.key.ljust(6), human_size(size) if size is not None else "?"]
    if ckpt.key in sam.RECOMMENDATIONS:
        parts.append(f"({sam.RECOMMENDATIONS[ckpt.key]})")
    return "  ".join(parts)


def _is_interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _select(catalog: list[sam.Checkpoint], sizes: dict[str, int | None]) -> sam.Checkpoint | None:
    """Arrow-key picker. Returns None if the user cancels."""
    picked: sam.Checkpoint | None = questionary.select(
        "Which checkpoint?",
        choices=[questionary.Choice(_label(c, sizes[c.key]), value=c) for c in catalog],
    ).ask()
    return picked


@app.command("list")
def list_checkpoints(json_out: JsonOpt = False) -> None:
    """List the available SAM checkpoints, with sizes and a recommendation."""
    with sam.make_client() as client:
        catalog = _load_catalog(client)
        sizes = {c.key: sam.remote_size(client, c) for c in catalog}

    if json_out:
        recommended = next((c.key for c in catalog if c.key in sam.RECOMMENDATIONS), None)
        emit_json(
            "sam list",
            {
                "baseUrl": sam.BASE_URL,
                "checkpoints": [
                    {
                        "key": strip_control(c.key),
                        "filename": strip_control(c.filename),
                        "description": strip_control(c.description),
                        "sizeBytes": sizes[c.key],
                        "recommendation": sam.RECOMMENDATIONS.get(c.key),
                    }
                    for c in catalog
                ],
            },
            [f"chasm sam download {strip_control(recommended or catalog[0].key)}"]
            if catalog
            else [],
        )
        return

    table = Table(title=f"SAM checkpoints  ({sam.BASE_URL})")
    table.add_column("name")
    table.add_column("file")
    table.add_column("size", justify="right")
    table.add_column("notes")
    for c in catalog:
        size = sizes[c.key]
        note = safe_text(c.description)  # scraped from the SAM README: untrusted text
        if c.key in sam.RECOMMENDATIONS:
            note += f"\n[green]{sam.RECOMMENDATIONS[c.key]}[/green]"
        table.add_row(
            safe_text(c.key),
            safe_text(c.filename),
            human_size(size) if size is not None else "?",
            note,
        )
    console.print(table)
    console.print("Download with: [bold]chasm sam download vit_b[/bold]")


@app.command()
def download(
    name: Annotated[
        str | None,
        typer.Argument(
            help="Checkpoint, e.g. vit_b (see `chasm sam list`). Omit to pick from a menu."
        ),
    ] = None,
    out: Annotated[
        Path, typer.Option("--out", "-o", file_okay=False, help="Destination directory.")
    ] = Path("checkpoints"),
    json_out: JsonOpt = False,
) -> None:
    """Download a SAM checkpoint. Resumes interrupted downloads; skips complete ones."""
    con = console_for(json_out, console)
    with sam.make_client() as client:
        catalog = _load_catalog(client)
        if name is None:
            if json_out:
                raise fail("--json needs a checkpoint name (see `chasm sam list`)")
            if not _is_interactive():
                raise fail("Name a checkpoint (see `chasm sam list`) or run in a terminal.")
            sizes = {c.key: sam.remote_size(client, c) for c in catalog}
            picked = _select(catalog, sizes)
            if picked is None:
                raise typer.Exit(1)
            ckpt, size = picked, sizes[picked.key]
        else:
            try:
                ckpt = sam.find_checkpoint(name, catalog)
            except sam.SamError as exc:
                raise fail(str(exc)) from exc
            size = sam.remote_size(client, ckpt)
        if size is None:
            raise fail(f"Could not reach {ckpt.url}")
        steps = [f"chasm sam process-swpc data/drawings -c {ckpt.key}"]
        if sam.is_complete(out / ckpt.filename, size):
            if json_out:
                emit_json(
                    "sam download",
                    {
                        "key": ckpt.key,
                        "filename": ckpt.filename,
                        "path": str((out / ckpt.filename).resolve()),
                        "sizeBytes": size,
                        "status": "skipped",
                    },
                    steps,
                )
                return
            con.print(f"[dim]skip: {ckpt.filename} already present in {out.resolve()}[/dim]")
            return

        con.print(f"{ckpt.filename} ({human_size(size)}) -> {out.resolve()}")
        try:
            with download_progress(con) as progress:
                task = progress.add_task(ckpt.filename, total=size)
                target = sam.download(
                    client, ckpt, out, size=size, on_progress=partial(progress.advance, task)
                )
        except (sam.SamError, httpx.HTTPError, OSError) as exc:
            raise fail(f"failed: {exc}") from exc
    if json_out:
        emit_json(
            "sam download",
            {
                "key": ckpt.key,
                "filename": ckpt.filename,
                "path": str(Path(target).resolve()),
                "sizeBytes": size,
                "status": "downloaded",
            },
            steps,
        )
        return
    console.print(f"[green]Saved {target}[/green]")


_DEFAULTS = MaskParams()
DRY_RUN_ROWS = 20


@app.command("process-swpc")
def process_swpc(
    input_dir: Annotated[
        Path,
        typer.Argument(
            exists=True, file_okay=False, help="Directory of drawings, e.g. data/drawings/2017."
        ),
    ] = Path("data/drawings"),
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            "-o",
            file_okay=False,
            help="Where to write the masks (never inside the data folder).",
        ),
    ] = Path("processed_data/sam_masks"),
    checkpoint: Annotated[
        str | None,
        typer.Option(
            "--checkpoint",
            "-c",
            help="Checkpoint file, or a name like vit_b found in --checkpoint-dir. "
            "Omit if exactly one is downloaded.",
            envvar="CHASM_SAM_CHECKPOINT",
        ),
    ] = None,
    checkpoint_dir: Annotated[
        Path, typer.Option(file_okay=False, help="Where downloaded checkpoints live.")
    ] = Path("checkpoints"),
    model_type: Annotated[
        str | None,
        typer.Option(help="vit_b/vit_l/vit_h. Inferred from the checkpoint file name."),
    ] = None,
    device: Annotated[
        list[str] | None,
        typer.Option(
            "--device",
            "-d",
            help="auto, cpu, cuda, cuda:0 ... Repeat to use several GPUs.",
            envvar="CHASM_SAM_DEVICE",
        ),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option(
            "--workers",
            "-j",
            min=1,
            help="Parallel processes (default: one per --device). Each loads its own model.",
            envvar="CHASM_SAM_WORKERS",
        ),
    ] = None,
    year: Annotated[
        str | None,
        typer.Option(
            "--year",
            help="Only INPUT_DIR/YYYY (one year of drawings). Outputs keep the YYYY/ folder.",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit", min=1, help="Process at most N images (after skipping finished ones)."
        ),
    ] = None,
    recursive: Annotated[
        bool, typer.Option("--recursive/--no-recursive", help="Include sub-folders.")
    ] = True,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Redo images that already have masks.")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", "-n", help="Show what would be processed.")
    ] = False,
    points_per_side: Annotated[
        int,
        typer.Option(
            min=1, help="Grid density of SAM prompts.", envvar="CHASM_SAM_POINTS_PER_SIDE"
        ),
    ] = _DEFAULTS.points_per_side,
    pred_iou_thresh: Annotated[
        float,
        typer.Option(
            min=0,
            max=1,
            help="Drop masks below this predicted IoU.",
            envvar="CHASM_SAM_PRED_IOU_THRESH",
        ),
    ] = _DEFAULTS.pred_iou_thresh,
    stability_score_thresh: Annotated[
        float,
        typer.Option(
            min=0,
            max=1,
            help="Drop masks below this stability score.",
            envvar="CHASM_SAM_STABILITY_SCORE_THRESH",
        ),
    ] = _DEFAULTS.stability_score_thresh,
    crop_n_layers: Annotated[
        int,
        typer.Option(
            min=0, help="Extra image-crop layers (0 disables).", envvar="CHASM_SAM_CROP_N_LAYERS"
        ),
    ] = _DEFAULTS.crop_n_layers,
    crop_n_points_downscale_factor: Annotated[
        int,
        typer.Option(
            min=1,
            help="Shrink points_per_side in each crop layer.",
            envvar="CHASM_SAM_CROP_N_POINTS_DOWNSCALE_FACTOR",
        ),
    ] = _DEFAULTS.crop_n_points_downscale_factor,
    remote: Annotated[
        bool,
        typer.Option(
            "--remote",
            help="Run on a Runpod GPU instead of this machine (needs --year and --max-hours). "
            "Uploads the year's drawings and chasm, launches a detached job and prints its id; "
            "fetch the masks later with `chasm sam import`.",
        ),
    ] = False,
    gpu: Annotated[
        list[str] | None,
        typer.Option(
            "--gpu", "-g", help="With --remote: GPU type id (see `chasm runpod gpus`); repeatable."
        ),
    ] = None,
    max_hours: Annotated[
        float | None,
        typer.Option(
            "--max-hours",
            min=0.01,
            help="With --remote: hard time limit enforced ON the pod (required). "
            "A year of vit_h takes about 1.5-3 h on a 24 GB GPU.",
            envvar="CHASM_GPU_MAX_HOURS",
        ),
    ] = None,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="With --remote: don't ask before launching.")
    ] = False,
    wait_for_job: Annotated[
        bool,
        typer.Option(
            "--wait", help="With --remote: wait for the job; the exit code mirrors the job."
        ),
    ] = False,
    project: Annotated[
        Path | None,
        typer.Option(
            "--project",
            file_okay=False,
            help="With --remote: chasm source checkout to ship (default: found from here).",
        ),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            help="With --remote: compute provider (default: $CHASM_PROVIDER, else runpod).",
            show_default=False,
        ),
    ] = None,
    json_out: JsonOpt = False,
) -> None:
    """Generate SAM segmentation masks for a directory of SWPC drawings.

    Writes one <name>-SAM_masks.npz per image under --out, mirroring INPUT_DIR's folder
    layout. Existing outputs are skipped, so an interrupted run can simply be re-run.
    Needs the ML extra: uv sync --extra ml

    With --year YYYY only INPUT_DIR/YYYY is processed. With --remote the same work runs on a
    Runpod GPU, one year per job:

    \b
    chasm sam process-swpc data/drawings --remote --year 2017 --max-hours 4 -g "NVIDIA A40" \
      --limit 3 --dry-run       # look first, then drop --dry-run (and --limit) to run
    chasm job wait JOB && chasm sam import JOB --year 2017
    """
    guard_output("--out", out)
    try:  # checked first: a wrong year should not wait for checkpoints or torch
        search_dir = sam_years.year_dir(input_dir, year) if year else input_dir
    except sam.SamError as exc:
        raise fail(str(exc), 2) from exc
    if remote:
        if year is None:
            raise fail("--remote runs one year per job: add --year YYYY", 2)
        if checkpoint or device or workers:
            raise fail(
                "--checkpoint, --device and --workers are for local runs; the pod downloads "
                "--model-type's checkpoint and uses its GPU",
                2,
            )
        _process_remote(
            input_dir=input_dir,
            year=year,
            model_type=model_type or "vit_h",
            limit=limit,
            params=MaskParams(
                points_per_side=points_per_side,
                pred_iou_thresh=pred_iou_thresh,
                stability_score_thresh=stability_score_thresh,
                crop_n_layers=crop_n_layers,
                crop_n_points_downscale_factor=crop_n_points_downscale_factor,
            ),
            gpus=gpu,
            max_hours=max_hours,
            yes=yes,
            dry_run=dry_run,
            wait_for_job=wait_for_job,
            project=project,
            provider=provider,
            json_out=json_out,
        )
        return
    try:
        ckpt_path = sam.find_local_checkpoint(checkpoint_dir, checkpoint)
        mtype = model_type or sam.infer_model_type(ckpt_path)
    except sam.SamError as exc:
        raise fail(str(exc)) from exc

    try:  # heavy imports happen only here, so other `sam` commands stay light
        from chasm.sam import model, segment
    except ImportError as exc:
        raise fail(f"Missing ML dependencies ({exc.name}). Run: uv sync --extra ml") from exc

    params = MaskParams(
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        crop_n_layers=crop_n_layers,
        crop_n_points_downscale_factor=crop_n_points_downscale_factor,
    )
    try:
        devices = [model.resolve_device(d) for d in (device or ["auto"])]
        images = segment.find_images(search_dir, recursive=recursive)
        todo, skipped = segment.plan(images, input_dir, out, overwrite=overwrite)
        if limit is not None:
            todo = todo[:limit]
    except sam.SamError as exc:
        raise fail(str(exc)) from exc

    n_workers = workers or len(devices)
    con = console_for(json_out, console)
    summary: dict[str, Any] = {
        "dryRun": dry_run,
        "checkpoint": ckpt_path.name,
        "modelType": mtype,
        "devices": devices,
        "workers": n_workers,
        "inputDir": str(input_dir.resolve()),
        "year": year,
        "limit": limit,
        "outDir": str(out.resolve()),
        "found": len(images),
        "toProcess": len(todo),
        "skipped": len(skipped),
        "done": 0,
        "failed": 0,
        "failures": [],
        "plan": [],
    }
    con.print(
        f"{len(images)} image(s) found: {len(todo)} to process, {len(skipped)} already done. "
        f"{ckpt_path.name} ({mtype}) on {', '.join(devices)}, {n_workers} worker(s) -> "
        f"{out.resolve()}"
    )
    if dry_run or not todo:
        if json_out:
            if dry_run:
                summary["plan"] = [
                    {
                        "image": image.relative_to(input_dir).as_posix(),
                        "output": dest.relative_to(out).as_posix(),
                    }
                    for image, dest in todo
                ]
            emit_json("sam process-swpc", summary, [f"chasm sam process-swpc {input_dir} -o {out}"])
            raise typer.Exit
        shown = todo[:DRY_RUN_ROWS] if dry_run else []
        for image, dest in shown:
            con.print(f"  {image.relative_to(input_dir)} -> {dest.relative_to(out)}")
        if dry_run and len(todo) > len(shown):
            con.print(f"  ... and {len(todo) - len(shown)} more")
        raise typer.Exit

    config = segment.WorkerConfig(ckpt_path, mtype, params)
    failed: list[segment.Result] = []
    try:
        with Progress(
            TextColumn("[bold]masks"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=con,
        ) as progress:
            task = progress.add_task("masks", total=len(todo))
            done = 0
            for result in segment.run(todo, config, devices, workers=n_workers):
                progress.advance(task)
                if result.status == "done":
                    done += 1
                if result.status == "failed":
                    failed.append(result)
                    error(f"failed: {result.image}: {result.error}")
    except (sam.SamError, OSError) as exc:  # e.g. bad checkpoint, unreadable file
        raise fail(str(exc)) from exc

    if json_out:
        summary.update(
            done=done,
            failed=len(failed),
            failures=[
                {"image": strip_control(str(r.image)), "error": strip_control(r.error or "")}
                for r in failed
            ],
        )
        emit_json("sam process-swpc", summary)
    if failed:
        raise fail(f"{len(failed)} image(s) failed; re-run to retry them.")
    if not json_out:
        console.print("[green]Done.[/green]")


def _process_remote(
    *,
    input_dir: Path,
    year: str,
    model_type: str,
    limit: int | None,
    params: MaskParams,
    gpus: list[str] | None,
    max_hours: float | None,
    yes: bool,
    dry_run: bool,
    wait_for_job: bool,
    project: Path | None,
    provider: str | None,
    json_out: bool,
) -> None:
    """`process-swpc --remote`: upload the year and chasm, then launch through `job submit`'s
    path (cost display, killswitch, confirmation, audit record), so nothing is spent unseen."""
    from chasm.commands import job as job_cmd
    from chasm.commands import runpod as runpod_cmd
    from chasm.compute import ComputeError, remote_sam

    if max_hours is None:
        raise fail(
            "--remote needs --max-hours (or CHASM_GPU_MAX_HOURS): the hard limit that stops a "
            "stuck job from billing. A year of vit_h takes about 1.5-3 h on a 24 GB GPU.",
            2,
        )
    chosen = job_cmd.resolve_gpus(gpus)
    try:
        upload_plan = remote_sam.plan_drawings_upload(input_dir, year)
        command = remote_sam.pod_command(year, model_type=model_type, limit=limit, params=params)
    except ComputeError as exc:
        raise fail(str(exc)) from exc
    backend = job_cmd.get_backend(provider)
    if not isinstance(backend, remote_sam.Uploader):
        raise fail(f"Provider {backend.name!r} can't upload data and code for --remote yet.")
    uploader: remote_sam.Uploader = backend
    con = console_for(json_out, console)
    with runpod_cmd.built_wheel(project, con) as wheel:
        spec = remote_sam.make_spec(
            backend.config.volume_ref(),
            command,
            chosen,
            requirement=wheel.requirement,
            max_hours=max_hours,
        )

        def prepare() -> None:
            """Copy the year and chasm to the volume (after the audit record, before launch)."""
            with download_progress(con) as progress:
                task = progress.add_task(f"Uploading {year}", total=upload_plan.total_bytes)
                remote_sam.upload_drawings(
                    uploader, upload_plan, on_progress=partial(progress.advance, task)
                )
            status = remote_sam.ship_wheel(uploader, wheel)
            con.print(f"[dim]chasm wheel {wheel.sha8}: {status}[/dim]")

        job_cmd.launch_job(
            backend,
            spec,
            chosen,
            yes=yes,
            dry_run=dry_run,
            wait_for_job=wait_for_job,
            wait_timeout=None,
            poll_interval=20.0,
            json_out=json_out,
            command="sam process-swpc",
            extra_plan={
                "year": year,
                "modelType": model_type,
                "limit": limit,
                "uploads": {
                    "source": str(upload_plan.source),
                    "destination": upload_plan.prefix,
                    "files": upload_plan.files,
                    "sizeBytes": upload_plan.total_bytes,
                },
                "wheel": runpod_cmd.wheel_data(wheel, "pending"),
            },
            extra_rows=[
                (
                    "drawings",
                    safe_text(
                        f"{upload_plan.files} files, {human_size(upload_plan.total_bytes)}: "
                        f"{upload_plan.source} -> {upload_plan.prefix}/ (unchanged files skipped)"
                    ),
                ),
                (
                    "chasm",
                    safe_text(f"{wheel.path.name} ({human_size(wheel.size)}) -> {wheel.key}"),
                ),
            ],
            prepare=prepare,
            next_steps=lambda job_id: [
                f"chasm job wait {job_id}",
                f"chasm sam import {job_id} --year {year}",
                f"chasm job logs {job_id}",
            ],
            confirm_prompt=f"Upload {year} and launch this SAM job?",
        )


@app.command("import")
def import_masks(
    job_id: Annotated[str, typer.Argument(help="The SAM job's id (printed by --remote).")],
    dest: Annotated[
        Path,
        typer.Option("--dest", file_okay=False, help="Where processed masks live."),
    ] = Path("processed_data/sam_masks"),
    year: Annotated[
        str | None, typer.Option("--year", help="Only import this year's masks.")
    ] = None,
    drawings: Annotated[
        Path,
        typer.Option(
            "--drawings",
            file_okay=False,
            help="Local drawings folder: used only to list drawings that still have no masks.",
        ),
    ] = Path("data/drawings"),
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite a different file already in --dest.")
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
    """Fetch a remote SAM job's masks into --dest/<year>/, checking every file first.

    Every .npz is validated with the same reader the GUI uses (a corrupt or hostile file is
    reported and never imported). Files go in atomically and nothing already in --dest is
    overwritten unless --force; identical files are left alone. The job's files stay on the
    volume. The result works with `chasm gui --sam-masks DEST`.

    Exit code: 0 all imported, 1 problems (unreadable or conflicting files, nothing found, or
    the job could not be read), 2 bad arguments or unknown job.
    """
    from chasm.commands import job as job_cmd
    from chasm.compute import ComputeError, JobState
    from chasm.compute.jobs import OUTPUT_DIR, valid_job_id
    from chasm.sam import importer

    guard_output("--dest", dest)
    if not valid_job_id(job_id):
        raise fail(f"Not a valid job id: {job_id!r} (see `chasm job list`)", 2)
    if year is not None:
        try:
            sam_years.parse_year(year)
        except sam.SamError as exc:
            raise fail(str(exc), 2) from exc
    backend = job_cmd.get_backend(provider)
    con = console_for(json_out, console)
    try:
        state = backend.status(job_id)
    except ComputeError as exc:
        raise fail(str(exc)) from exc
    if state.state is JobState.UNKNOWN:
        raise fail(f"{job_id}: {state.detail or 'unknown job'} (see `chasm job list`)", 2)
    if state.state is not JobState.SUCCEEDED:
        warn(
            f"{safe_text(job_id)} is {state.state.value}: importing the masks written so far "
            "(check `chasm job status`)."
        )
    with tempfile.TemporaryDirectory(prefix="chasm-import-") as tmp:
        try:
            with con.status("Downloading..."):
                backend.pull(job_id, Path(tmp))
        except (ComputeError, OSError) as exc:
            raise fail(str(exc)) from exc
        report = importer.import_outputs(
            Path(tmp) / job_id / OUTPUT_DIR,
            dest,
            year=year,
            force=force,
            drawings=drawings if drawings.is_dir() else None,
        )
    steps = [f"chasm gui --sam-masks {dest}"]
    if json_out:
        emit_json(
            "sam import",
            {
                "jobId": strip_control(job_id),
                "dest": str(dest.resolve()),
                "year": year,
                "found": report.found,
                "otherYears": report.other_years,
                "masks": report.masks,
                "imported": len(report.imported),
                "unchanged": len(report.unchanged),
                "replaced": len(report.replaced),
                "conflicts": [strip_control(c) for c in report.conflicts],
                "unreadable": [
                    {"file": strip_control(f), "error": strip_control(why)}
                    for f, why in report.unreadable
                ],
                "missingOutputs": (
                    [strip_control(m) for m in report.missing]
                    if report.missing is not None
                    else None
                ),
            },
            steps,
        )
    else:
        _print_import(report, job_id)
    if report.found == 0:
        raise fail(
            f"No SAM mask files for {safe_text(job_id)}"
            + (f" in {year}" if year else "")
            + ". If the job failed, see `chasm job logs`."
        )
    if not report.ok:
        raise typer.Exit(1)


def _print_import(report: Any, job_id: str) -> None:
    """Human summary of an import. Names come from the volume: printed as plain text."""
    where = safe_text(str(report.dest.resolve()))
    console.print(
        f"{report.found} mask file(s) in {safe_text(job_id)} ({report.masks} masks): "
        f"[green]{len(report.imported)} imported[/green], {len(report.unchanged)} already there"
        + (f", {len(report.replaced)} replaced" if report.replaced else "")
        + f" -> {where}"
    )
    for rel, why in report.unreadable:
        error(f"not imported (unreadable): {rel}: {why}")
    for rel in report.conflicts:
        error(f"not imported (differs from the file in {report.dest}; use --force): {rel}")
    if report.missing:
        warn(
            f"{len(report.missing)} drawing(s) have no masks yet, "
            f"e.g. {safe_text(report.missing[0])}"
        )
    elif report.missing is not None:
        console.print("[green]Every local drawing for this selection has masks.[/green]")
    console.print(f"View them: chasm gui --sam-masks {report.dest}", markup=False, highlight=False)
