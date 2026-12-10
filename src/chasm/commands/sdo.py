"""`chasm sdo` - plan and download SDO maps (AIA + HMI) from JSOC as 512 px FITS files."""

import logging
from datetime import datetime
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
from rich.table import Table

from chasm import jsoc
from chasm.data.sdo import WAVELENGTHS
from chasm.jsoc.client import make_client
from chasm.ui import (
    JsonOpt,
    confirm_or_fail,
    console_for,
    emit_json,
    error,
    fail,
    guard_output,
    help_when_bare,
    out,
    strip_control,
)

log = logging.getLogger(__name__)
console = out

app = typer.Typer(help="Plan and download SDO maps (AIA + HMI) from JSOC.")


@app.callback(invoke_without_command=True)
def _group(ctx: typer.Context) -> None:
    help_when_bare(ctx)


DatesOpt = Annotated[
    Path | None,
    typer.Option(
        "--dates",
        dir_okay=False,
        help="Text file, one day per line: YYYY-MM-DD or YYYY-MM-DDTHH:MM (e.g. a dates list).",
    ),
]
YearOpt = Annotated[
    int | None,
    typer.Option(
        "--year",
        min=1990,
        max=2100,
        help="One year: the days of --dates in that year, or (alone) the drawings of that year.",
    ),
]
DrawingsOpt = Annotated[
    Path,
    typer.Option(
        "--drawings",
        file_okay=False,
        help="Drawings folder: a day's request time is its drawing's time.",
    ),
]
TimeOpt = Annotated[
    str,
    typer.Option(
        "--time",
        help="UTC time (HH:MM) for a day that has neither a time in --dates nor a drawing.",
    ),
]
ToleranceOpt = Annotated[
    float,
    typer.Option(
        "--tolerance-minutes",
        min=0.0,
        max=1440.0,
        help="Accept a JSOC record whose T_REC is at most this far from the requested time.",
        envvar="CHASM_SDO_TOLERANCE_MINUTES",
    ),
]
OutOpt = Annotated[
    Path,
    typer.Option(
        "--out",
        "-o",
        file_okay=False,
        help="Maps go to <out>/aia/<year>/<wavelength>/<day>.fits (use with --extra-aia-dir). "
        "Never inside the data folder.",
    ),
]
LimitOpt = Annotated[
    int | None, typer.Option("--limit", min=1, help="Only the first N days (by date).")
]


def _items(
    dates: Path | None,
    year: int | None,
    drawings: Path,
    time: str,
    out_dir: Path,
    limit: int | None,
) -> tuple[dict[str, datetime], list[jsoc.Item]]:
    try:
        times = jsoc.resolve_times(
            days_file=dates, year=year, drawings_dir=drawings, default_time=time
        )
    except jsoc.JsocError as exc:
        raise fail(str(exc), 2) from exc
    if limit:
        times = dict(list(times.items())[:limit])
    if not times:
        raise fail("No days selected: the dates file (or --year) matched nothing", 2)
    return times, jsoc.build_items(times, out_dir)


def _row(item: jsoc.Item, out_dir: Path) -> dict[str, Any]:
    return {
        "day": item.day,
        "time": f"{item.when:%H:%M}",
        "wavelength": item.wavelength,
        "query": item.query,
        "output": item.output.relative_to(out_dir).as_posix(),
        "exists": item.output.is_file(),
    }


def _table(rows: list[dict[str, Any]], title: str) -> Table:
    table = Table(title=title)
    for column in ("day", "time", "channel", "query", "output"):
        table.add_column(column)
    for r in rows:
        table.add_row(r["day"], r["time"], str(r["wavelength"]), r["query"], r["output"])
    return table


def _counts(items: list[jsoc.Item], force: bool) -> tuple[int, int, int]:
    present = sum(i.output.is_file() for i in items)
    to_fetch = len(items) if force else len(items) - present
    return present, to_fetch, to_fetch * jsoc.REQUESTS_PER_ITEM


@app.command()
def plan(
    dates: DatesOpt = None,
    year: YearOpt = None,
    drawings: DrawingsOpt = Path("data/drawings"),
    time: TimeOpt = jsoc.DEFAULT_TIME,
    tolerance_minutes: ToleranceOpt = float(jsoc.DEFAULT_TOLERANCE_MINUTES),
    out_dir: OutOpt = Path("processed_data/sdo"),
    limit: LimitOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Show the JSOC queries a download would make (offline: contacts nothing).

    Days come from --dates (a file) or from the drawing file names of --year in --drawings. For
    every day the eight maps (AIA 94 131 171 193 211 304 335 and HMI 6173) get one record query
    at the day's time. Also prints the tolerance rule, how many maps already exist in --out, and
    the number of requests to JSOC that `sdo download` would send.
    """
    con = console_for(json_out, console)
    times, items = _items(dates, year, drawings, time, out_dir, limit)
    present, to_fetch, requests = _counts(items, False)
    rows = [_row(i, out_dir) for i in items]
    rule = jsoc.tolerance_rule(tolerance_minutes)
    data = {
        "days": len(times),
        "channels": list(WAVELENGTHS),
        "outDir": str(out_dir.resolve()),
        "toleranceMinutes": tolerance_minutes,
        "toleranceRule": rule,
        "maps": len(items),
        "present": present,
        "toFetch": to_fetch,
        "estimatedRequests": requests,
        "queries": rows,
    }
    if json_out:
        emit_json("sdo plan", data, ["chasm sdo download --dry-run"])
        return
    con.print(_table(rows[:20], "JSOC queries"))
    if len(rows) > 20:
        con.print(f"... and {len(rows) - 20} more")
    con.print(rule)
    con.print(
        f"{len(times)} day(s) x {len(WAVELENGTHS)} channels = {len(items)} maps; "
        f"{present} already in {out_dir}, {to_fetch} to fetch "
        f"(about {requests} requests to JSOC)."
    )
    con.print("Next: chasm sdo download --dry-run")


def _progress(con: Any) -> Progress:
    return Progress(
        TextColumn("[bold]maps"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=con,
    )


@app.command()
def download(
    dates: DatesOpt = None,
    year: YearOpt = None,
    drawings: DrawingsOpt = Path("data/drawings"),
    time: TimeOpt = jsoc.DEFAULT_TIME,
    tolerance_minutes: ToleranceOpt = float(jsoc.DEFAULT_TOLERANCE_MINUTES),
    out_dir: OutOpt = Path("processed_data/sdo"),
    limit: LimitOpt = None,
    workers: Annotated[
        int,
        typer.Option(
            "--workers",
            "-j",
            min=1,
            max=8,
            help="Parallel maps (JSOC limits concurrent exports; more is not always faster).",
            envvar="CHASM_SDO_WORKERS",
        ),
    ] = 4,
    email: Annotated[
        str | None,
        typer.Option(
            "--email",
            envvar=jsoc.EMAIL_ENV,
            help="Your e-mail registered at JSOC (never stored, printed or logged).",
        ),
    ] = None,
    keep_full: Annotated[
        bool,
        typer.Option("--keep-full", help="Also keep the full-size originals in <out>/full/aia/."),
    ] = False,
    force: Annotated[
        bool, typer.Option("--force", help="Fetch and convert even when the 512 px map exists.")
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Don't ask before sending requests to JSOC.")
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", "-n", help="Show the plan and the request estimate; send nothing."
        ),
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """Download SDO maps from JSOC and write them as 512 px FITS (needs `uv sync --extra jsoc`).

    For each day and each of the eight channels: ask JSOC for the record nearest the day's time
    (accepted within --tolerance-minutes), export and download the full-size file, then convert
    it with the same code as `chasm prep sdo --raw`, so the result is the preprocessed map of the
    published dataset (<out>/aia/<year>/<wavelength>/<day>.fits). The full-size file is deleted
    unless --keep-full. Maps that exist are skipped; re-running continues where it stopped.

    JSOC needs the e-mail you registered there: --email or CHASM_JSOC_EMAIL (also read from
    .env); it is never printed or logged. A real run shows how many requests it will send and
    asks first (--yes skips the question). --dry-run contacts nothing and needs no e-mail. A map
    with no record inside the tolerance is reported as unavailable (exit 1).
    """
    guard_output("--out", out_dir)
    con = console_for(json_out, console)
    times, items = _items(dates, year, drawings, time, out_dir, limit)
    present, to_fetch, requests = _counts(items, force)
    todo = items if force else [i for i in items if not i.output.is_file()]

    def summary(results: list[jsoc.ItemResult]) -> dict[str, Any]:
        count = {
            s: sum(r.status == s for r in results)
            for s in ("done", "skipped", "unavailable", "failed")
        }
        return {
            "dryRun": dry_run,
            "outDir": str(out_dir.resolve()),
            "keepFull": keep_full,
            "toleranceMinutes": tolerance_minutes,
            "workers": workers,
            "days": len(times),
            "channels": list(WAVELENGTHS),
            "maps": len(items),
            "present": present,
            "toFetch": to_fetch,
            "estimatedRequests": requests,
            "done": count["done"],
            "skipped": count["skipped"],
            "unavailable": count["unavailable"],
            "failed": count["failed"],
            "problems": [
                {
                    "day": r.day,
                    "wavelength": r.wavelength,
                    "status": r.status,
                    "error": strip_control(r.error or ""),
                }
                for r in results
                if r.status in ("unavailable", "failed")
            ],
            "plan": [_row(i, out_dir) for i in todo] if dry_run else [],
        }

    address = ""
    if todo and not dry_run:  # fail before saying anything when the run cannot start
        try:
            address = jsoc.check_email(email)
            jsoc.require_conversion_stack()
        except jsoc.JsocError as exc:
            raise fail(str(exc), 2 if "e-mail" in str(exc) else 1) from exc
    con.print(
        f"{len(times)} day(s) x {len(WAVELENGTHS)} channels = {len(items)} maps: {to_fetch} to "
        f"fetch, {present} present. About {requests} requests to JSOC "
        f"({jsoc.REQUESTS_PER_ITEM} per map plus export status checks) -> {out_dir.resolve()}"
    )
    con.print(jsoc.tolerance_rule(tolerance_minutes))

    if dry_run:
        if json_out:
            emit_json("sdo download", summary([]), ["chasm sdo download --yes"])
            return
        con.print(_table([_row(i, out_dir) for i in todo[:20]], "Would fetch"))
        if len(todo) > 20:
            con.print(f"... and {len(todo) - 20} more")
        return
    if not todo:
        if json_out:
            emit_json("sdo download", summary([]), ["chasm train check"])
        else:
            con.print("[green]Nothing to do: every map is already there.[/green]")
        return

    confirm_or_fail(
        f"Send about {requests} requests to JSOC for {len(todo)} map(s)?", yes, json_mode=json_out
    )
    try:
        client = make_client(address)
    except jsoc.JsocError as exc:
        raise fail(str(exc)) from exc

    results: list[jsoc.ItemResult] = []
    with _progress(con) as progress:
        task = progress.add_task("maps", total=len(todo))
        for result in jsoc.run_items(
            client,
            todo,
            out_dir,
            tolerance=tolerance_minutes,
            workers=workers,
            keep_full=keep_full,
            force=force,
        ):
            results.append(result)
            progress.advance(task)

    bad = [r for r in results if r.status in ("unavailable", "failed")]
    if json_out:
        emit_json("sdo download", summary(results), ["chasm train check", "chasm sdo plan"])
    for r in bad:
        error(f"{r.status}: {r.day} {r.wavelength}: {r.error}")
    if bad:
        raise fail(f"{len(bad)} map(s) not downloaded; re-run to retry.")
    if not json_out:
        con.print("[green]Done.[/green]")
