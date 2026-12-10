"""`chasm prep` — turn drawings, selections and SDO maps into training inputs."""

import logging
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from chasm.data import dates as dates_mod
from chasm.data.errors import DataError
from chasm.data.sdo import SdoDataset
from chasm.prep.errors import PrepError
from chasm.ui import (
    JsonOpt,
    console_for,
    emit_json,
    error,
    fail,
    guard_output,
    help_when_bare,
    safe_text,
    strip_control,
)
from chasm.ui import out as _out

log = logging.getLogger(__name__)

app = typer.Typer(help="Prepare training inputs: masks from annotations, normalized SDO cubes.")

DRY_RUN_ROWS = 20
_DATA_DIR_DEFAULT = Path("data")

DataDirOpt = Annotated[
    Path,
    typer.Option(
        "--data-dir",
        "-d",
        file_okay=False,
        help="Folder holding the *_dates.txt files (used when --dates is a dataset name).",
        envvar="CHASM_TRAIN_DATA_DIR",
    ),
]
DatesOpt = Annotated[
    str | None,
    typer.Option(
        "--dates",
        help="Only these days: a dataset name (971, 1112, 1407) or a file with one "
        "YYYY-MM-DD per line.",
    ),
]
YearOpt = Annotated[int | None, typer.Option("--year", min=1990, max=2100, help="Only one year.")]
LimitOpt = Annotated[
    int | None, typer.Option("--limit", min=1, help="Process at most N days (after skipping).")
]
ForceOpt = Annotated[bool, typer.Option("--force", help="Rewrite outputs that already exist.")]
DryRunOpt = Annotated[
    bool, typer.Option("--dry-run", "-n", help="Show what would be written; write nothing.")
]


@app.callback(invoke_without_command=True)
def _group(ctx: typer.Context) -> None:
    help_when_bare(ctx)


def _resolve_dates(spec: str | None, data_dir: Path) -> list[str] | None:
    if spec is None:
        return None
    try:
        return dates_mod.resolve_dates(spec, data_dir)
    except DataError as exc:
        raise fail(str(exc), 2) from exc


def _progress(con: Any, label: str) -> Progress:
    return Progress(
        TextColumn(f"[bold]{label}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=con,
    )


def _failures(failed: list[Any]) -> list[dict[str, str]]:
    return [{"date": r.date, "error": strip_control(r.error or "")} for r in failed]


@app.command()
def masks(
    drawings_dir: Annotated[
        Path,
        typer.Argument(
            exists=True, file_okay=False, help="Directory of SWPC drawings, e.g. data/drawings."
        ),
    ] = Path("data/drawings"),
    selections: Annotated[
        Path,
        typer.Option(
            "--selections",
            "-s",
            exists=True,
            file_okay=False,
            help="Directory of tool selections (DATA-*.npz); matched to drawings by date.",
            envvar="CHASM_PREP_SELECTIONS",
        ),
    ] = Path("data/tool_selections"),
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            "-o",
            file_okay=False,
            help="Where to write YYYY-MM-DD.npy (never inside the data folder).",
        ),
    ] = Path("processed_data/train_inputs/masks"),
    year: YearOpt = None,
    dates: DatesOpt = None,
    limit: LimitOpt = None,
    exclude_flagged: Annotated[
        bool,
        typer.Option(
            "--exclude-flagged",
            help="Leave out selections the annotator flagged (the paper keeps them).",
        ),
    ] = False,
    zenodo_layout: Annotated[
        bool,
        typer.Option(
            "--zenodo-layout",
            help="Write (512, 512, 1) int16 like the Zenodo masks, not (512, 512) uint8.",
        ),
    ] = False,
    force: ForceOpt = False,
    dry_run: DryRunOpt = False,
    data_dir: DataDirOpt = _DATA_DIR_DEFAULT,
    json_out: JsonOpt = False,
) -> None:
    """Build whole-disk training masks from the annotators' selections.

    Finds the solar disk drawn on each sheet (Hough circle), merges every selected region,
    crops to the disk, and scales it onto the 512x512 SDO frame (limb at 512/2.2 px). One
    YYYY-MM-DD.npy per annotated day; existing files are skipped unless --force. Needs OpenCV:
    uv sync --extra ml (or --extra gui).

    \b
    chasm prep masks data/drawings --dates 1112 --dry-run
    chasm prep masks data/drawings --year 2017 -o processed_data/train_inputs/masks
    """
    guard_output("--out", out, data_dir)
    try:  # heavy import only here, so `chasm --help` and other commands stay light
        from chasm.prep import batch
        from chasm.prep import masks as prep_masks
    except ImportError as exc:
        raise fail(f"Missing dependencies ({exc.name}). Run: uv sync --extra ml") from exc

    wanted = _resolve_dates(dates, data_dir)
    try:
        plan = batch.plan_masks(
            drawings_dir,
            selections,
            out,
            dates=None if wanted is None else set(wanted),
            year=year,
            force=force,
            limit=limit,
        )
    except DataError as exc:
        raise fail(str(exc)) from exc

    con = console_for(json_out, _out)
    summary: dict[str, Any] = {
        "dryRun": dry_run,
        "drawingsDir": str(drawings_dir.resolve()),
        "selectionsDir": str(selections.resolve()),
        "outDir": str(out.resolve()),
        "zenodoLayout": zenodo_layout,
        "includeFlagged": not exclude_flagged,
        "found": plan.found,
        "toProcess": len(plan.todo),
        "skipped": len(plan.skipped),
        "unannotated": len(plan.unannotated),
        "duplicateDates": [{"date": d, "drawings": n} for d, n in sorted(plan.duplicates.items())],
        "done": 0,
        "failed": 0,
        "limit": limit,
        "failures": [],
        "plan": [],
    }
    con.print(
        f"{plan.found} day(s) with a drawing: {len(plan.todo)} to process, "
        f"{len(plan.skipped)} already done, {len(plan.unannotated)} without annotation "
        f"-> {out.resolve()}"
    )
    for date, names in sorted(plan.duplicates.items()):
        names_text = safe_text(", ".join(names))
        con.print(f"[yellow]{date} has {len(names)} drawings ({names_text}); using the first[/]")
    next_steps = [f"chasm prep sdo --out {out.parent / 'cubes'}"]
    if dry_run or not plan.todo:
        if dry_run:
            summary["plan"] = [
                {"date": j.date, "drawing": j.drawing.name, "output": j.output.name}
                for j in plan.todo
            ]
        if json_out:
            emit_json("prep masks", summary, next_steps)
            return
        for job in plan.todo[:DRY_RUN_ROWS] if dry_run else []:
            con.print(f"  {job.date}  {safe_text(job.drawing.name)} -> {job.output.name}")
        if dry_run and len(plan.todo) > DRY_RUN_ROWS:
            con.print(f"  ... and {len(plan.todo) - DRY_RUN_ROWS} more")
        return

    failed = []
    done = 0
    with _progress(con, "masks") as progress:
        task = progress.add_task("masks", total=len(plan.todo))
        for result in batch.run_masks(
            plan.todo,
            include_flagged=not exclude_flagged,
            zenodo_layout=zenodo_layout,
            size=prep_masks.SIZE,
        ):
            progress.advance(task)
            if result.status == "done":
                done += 1
            else:
                failed.append(result)
                error(f"failed: {result.date}: {safe_text(result.error or '')}")
    summary.update(done=done, failed=len(failed), failures=_failures(failed))
    if json_out:
        emit_json("prep masks", summary, next_steps)
    if failed:
        raise fail(f"{len(failed)} day(s) failed; re-run to retry them.")
    con.print(f"[green]Done: {done} mask(s) written.[/green]")


@app.command()
def sdo(
    src_dir: Annotated[
        Path,
        typer.Argument(
            file_okay=False, help="Data root holding aia/<year>/<wavelength>/<date>.fits."
        ),
    ] = Path("data"),
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            "-o",
            file_okay=False,
            help="Where to write YYYY-MM-DD.npy (never inside the data folder).",
        ),
    ] = Path("processed_data/train_inputs/cubes"),
    year: YearOpt = None,
    dates: DatesOpt = None,
    limit: LimitOpt = None,
    raw: Annotated[
        bool,
        typer.Option(
            "--raw",
            help="Convert the RAW 4096 px Level-1 FITS under SRC_DIR/aia into preprocessed "
            "512 px FITS under OUT/aia (needs the sdo extra).",
        ),
    ] = False,
    calibrate: Annotated[
        bool,
        typer.Option(
            "--calibrate",
            help="With --raw: also correct AIA degradation and divide by exposure time (the old "
            "code's DN/s). The published files are plain DN, so this does NOT match them.",
        ),
    ] = False,
    correction_table: Annotated[
        Path | None,
        typer.Option(
            "--correction-table",
            exists=True,
            dir_okay=False,
            help="With --calibrate: a local aia_V*_response_table.txt (else aiapy downloads one).",
        ),
    ] = None,
    force: ForceOpt = False,
    dry_run: DryRunOpt = False,
    json_out: JsonOpt = False,
) -> None:
    """Convert AIA/HMI FITS into model-ready cubes, or raw FITS into preprocessed FITS.

    Per day: the 8 maps (AIA 94-335, HMI 6173) are clipped, asinh-stretched (HMI linear) and
    scaled to [-1, 1], stacked as float16 (8, 512, 512) and written to OUT/YYYY-MM-DD.npy.
    Existing files are skipped unless --force. Days default to the 1407 list in SRC_DIR.
    Needs astropy: uv sync --extra train

    With --raw, instead: every 4096 px file under SRC_DIR/aia/<year>/<wavelength>/ (some days of
    the Zenodo download are still raw) is rotated to solar north, recentred and rescaled so the
    limb sits at 232.73 px in a 512 px frame (cubic interpolation), and written to
    OUT/aia/<year>/<wavelength>/<date>.fits like the published files (plain DN). Files that are
    already 512 px are left alone; nothing under SRC_DIR is ever written. Copy the results over
    the originals yourself. Needs sunpy: uv sync --extra sdo

    \b
    chasm prep sdo data --dates 1112 --dry-run
    chasm prep sdo data --year 2017 --limit 5
    chasm prep sdo data --raw --out processed_data/aia_fixed --dry-run
    """
    guard_output("--out", out, src_dir)
    if raw:
        _sdo_raw(
            src_dir,
            out,
            year=year,
            dates=dates,
            limit=limit,
            calibrate=calibrate,
            correction_table=correction_table,
            force=force,
            dry_run=dry_run,
            json_out=json_out,
        )
        return
    if calibrate or correction_table is not None:
        raise fail("--calibrate and --correction-table only work with --raw", 2)
    if not src_dir.is_dir():
        raise fail(f"{src_dir} is not a directory", 2)
    try:
        from chasm.prep import batch
    except ImportError as exc:
        raise fail(f"Missing dependencies ({exc.name}). Run: uv sync --extra train") from exc

    spec = dates if dates is not None else "1407"
    try:
        days = dates_mod.resolve_dates(spec, src_dir)
    except DataError as exc:
        hint = "" if dates is not None else " (pass --dates FILE to choose the days)"
        raise fail(f"{exc}{hint}", 2) from exc
    plan = batch.plan_cubes(days, out, year=year, force=force, limit=limit)

    con = console_for(json_out, _out)
    dataset = SdoDataset(src_dir)
    summary: dict[str, Any] = {
        "dryRun": dry_run,
        "srcDir": str(src_dir.resolve()),
        "outDir": str(out.resolve()),
        "raw": False,
        "calibrate": False,
        "found": plan.found,
        "prepared": 0,
        "toProcess": len(plan.todo),
        "skipped": len(plan.skipped),
        "done": 0,
        "failed": 0,
        "limit": limit,
        "failures": [],
        "plan": [],
    }
    con.print(
        f"{plan.found} day(s): {len(plan.todo)} to process, {len(plan.skipped)} already done "
        f"-> {out.resolve()}"
    )
    next_steps = ["chasm train check"]
    if dry_run or not plan.todo:
        if dry_run:
            summary["plan"] = [{"date": j.date, "output": j.output.name} for j in plan.todo]
        if json_out:
            emit_json("prep sdo", summary, next_steps)
            return
        for job in plan.todo[:DRY_RUN_ROWS] if dry_run else []:
            con.print(f"  {job.date} -> {job.output.name}")
        if dry_run and len(plan.todo) > DRY_RUN_ROWS:
            con.print(f"  ... and {len(plan.todo) - DRY_RUN_ROWS} more")
        return

    failed = []
    done = 0
    try:
        with _progress(con, "cubes") as progress:
            task = progress.add_task("cubes", total=len(plan.todo))
            for result in batch.run_cubes(dataset, plan.todo):
                progress.advance(task)
                if result.status == "done":
                    done += 1
                else:
                    failed.append(result)
                    error(f"failed: {result.date}: {safe_text(result.error or '')}")
    except ImportError as exc:  # astropy is imported on the first FITS read
        raise fail(f"Missing dependencies ({exc.name}). Run: uv sync --extra train") from exc
    summary.update(done=done, failed=len(failed), failures=_failures(failed))
    if json_out:
        emit_json("prep sdo", summary, next_steps)
    if failed:
        raise fail(f"{len(failed)} day(s) failed; re-run to retry them.")
    con.print(f"[green]Done: {done} cube(s) written.[/green]")


def _sdo_raw(
    src_dir: Path,
    out: Path,
    *,
    year: int | None,
    dates: str | None,
    limit: int | None,
    calibrate: bool,
    correction_table: Path | None,
    force: bool,
    dry_run: bool,
    json_out: bool,
) -> None:
    """`prep sdo --raw`: raw 4096 px FITS -> preprocessed 512 px FITS (needs the `sdo` extra)."""
    if not (src_dir / "aia").is_dir():
        raise fail(f"{src_dir / 'aia'} is not a directory", 2)
    if correction_table is not None and not calibrate:
        raise fail("--correction-table needs --calibrate", 2)
    try:  # sunpy is heavy: imported only here
        from chasm.prep import raw as prep_raw
    except ImportError as exc:
        raise fail(f"Missing dependencies ({exc.name}). Run: uv sync --extra sdo") from exc
    wanted = None
    if dates is not None:
        try:
            wanted = set(dates_mod.resolve_dates(dates, src_dir))
        except DataError as exc:
            raise fail(str(exc), 2) from exc
    try:
        plan = prep_raw.plan_raw(src_dir, out, dates=wanted, year=year, force=force, limit=limit)
    except (PrepError, DataError) as exc:
        raise fail(str(exc), 2) from exc

    con = console_for(json_out, _out)
    summary: dict[str, Any] = {
        "dryRun": dry_run,
        "srcDir": str(src_dir.resolve()),
        "outDir": str(out.resolve()),
        "raw": True,
        "calibrate": calibrate,
        "found": plan.found,
        "prepared": plan.prepared,
        "toProcess": len(plan.todo),
        "skipped": len(plan.skipped),
        "done": 0,
        "failed": 0,
        "limit": limit,
        "failures": [],
        "plan": [],
    }
    con.print(
        f"{plan.found} map(s): {len(plan.todo)} raw to convert, {len(plan.skipped)} already "
        f"done, {plan.prepared} already preprocessed (left alone) -> {out.resolve()}"
    )
    for name, why in sorted(plan.unreadable.items()):
        con.print(f"[yellow]skipped {safe_text(name)}: {safe_text(why)}[/]")
    next_steps = ["chasm train check --dataset 1112"]
    if dry_run or not plan.todo:
        if dry_run:
            summary["plan"] = [
                {"date": j.date, "output": j.output.relative_to(out).as_posix()} for j in plan.todo
            ]
        if json_out:
            emit_json("prep sdo", summary, next_steps)
            return
        for job in plan.todo[:DRY_RUN_ROWS] if dry_run else []:
            con.print(f"  {job.date} {job.wavelength} -> {job.output.relative_to(out).as_posix()}")
        if dry_run and len(plan.todo) > DRY_RUN_ROWS:
            con.print(f"  ... and {len(plan.todo) - DRY_RUN_ROWS} more")
        return

    table = None
    if calibrate:
        try:
            table = prep_raw.load_correction_table(correction_table)
        except (PrepError, ImportError) as exc:
            raise fail(str(exc)) from exc
    failed: list[Any] = []
    done = 0
    with _progress(con, "raw maps") as progress:
        task = progress.add_task("raw maps", total=len(plan.todo))
        for result in prep_raw.run_raw(plan.todo, calibrate=calibrate, correction_table=table):
            progress.advance(task)
            if result.status == "done":
                done += 1
            else:
                failed.append(result)
                error(f"failed: {result.date} {result.wavelength}: {safe_text(result.error or '')}")
    summary.update(
        done=done,
        failed=len(failed),
        failures=[
            {"date": r.date, "error": f"{r.wavelength}: {strip_control(r.error or '')}"}
            for r in failed
        ],
    )
    if json_out:
        emit_json("prep sdo", summary, next_steps)
    if failed:
        raise fail(f"{len(failed)} map(s) failed; re-run to retry them.")
    con.print(f"[green]Done: {done} map(s) written to {out.resolve()}.[/green]")


def _register_dates() -> None:
    """`prep dates` lives in prep_dates.py; registered here so --help lists it with the group."""
    from chasm.commands import prep_dates

    app.command("dates")(prep_dates.derive)


_register_dates()
