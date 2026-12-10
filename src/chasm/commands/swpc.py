"""`chasm swpc` - list and download the SWPC (Boulder) full-sun drawings from NOAA NGDC."""

import logging
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Annotated, Any

import httpx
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

from chasm import swpc
from chasm.ui import (
    JsonOpt,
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

app = typer.Typer(help="List and download the SWPC full-sun drawings from NOAA NGDC.")


@app.callback(invoke_without_command=True)
def _group(ctx: typer.Context) -> None:
    help_when_bare(ctx)


YearOpt = Annotated[
    int,
    typer.Option(
        "--year", min=1980, max=2100, help="Year of the drawings.", envvar="CHASM_SWPC_YEAR"
    ),
]
DelayOpt = Annotated[
    float,
    typer.Option(
        "--delay",
        min=0.0,
        max=60.0,
        help="Seconds to wait between requests to NGDC (be polite to a public archive).",
        envvar="CHASM_SWPC_DELAY",
    ),
]


def _year_listing(
    year: int, delay: float
) -> tuple[httpx.Client, list[swpc.Drawing], swpc.Throttle]:
    client = swpc.make_client()
    throttle = swpc.Throttle(delay)
    try:
        return client, swpc.fetch_year(client, year, throttle), throttle
    except swpc.SwpcError as exc:
        client.close()
        raise fail(f"Could not list the drawings of {year}: {exc}") from exc


def _hint(year: int) -> str:
    return f"chasm swpc download --year {year}"


@app.command("list")
def list_drawings(
    year: YearOpt, delay: DelayOpt = swpc.DEFAULT_DELAY, json_out: JsonOpt = False
) -> None:
    """List the drawings NGDC has for a year (reads the twelve month pages, downloads nothing)."""
    client, drawings, _ = _year_listing(year, delay)
    client.close()
    per_month = Counter(d.when.month for d in drawings)
    if json_out:
        emit_json(
            "swpc list",
            {
                "year": year,
                "baseUrl": swpc.BASE_URL,
                "total": len(drawings),
                "months": [{"month": m, "files": per_month[m]} for m in sorted(per_month)],
                "files": [
                    {"name": d.name, "kind": d.ext, "day": d.day, "url": d.url} for d in drawings
                ],
            },
            [_hint(year)] if drawings else [],
        )
        return
    table = Table(title=f"SWPC drawings {year}")
    table.add_column("month", justify="right")
    table.add_column("files", justify="right")
    for month in sorted(per_month):
        table.add_row(f"{month:02d}", str(per_month[month]))
    console.print(table)
    pdfs = sum(d.ext == "pdf" for d in drawings)
    console.print(f"{len(drawings)} drawing(s) in {year} ({pdfs} PDF, {len(drawings) - pdfs} JPG)")
    if drawings:
        console.print(f"Download them with: {_hint(year)}")


def _progress(con: Any) -> Progress:
    return Progress(
        TextColumn("[bold]drawings"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=con,
    )


@app.command()
def download(
    year: YearOpt,
    out_dir: Annotated[
        Path,
        typer.Option(
            "--out",
            "-o",
            file_okay=False,
            help="Destination; files go to <out>/<year>/. Never inside the data folder. Pass the "
            "folder to the commands that read drawings (e.g. --drawings processed_data/drawings).",
        ),
    ] = Path("processed_data/drawings"),
    convert: Annotated[
        bool,
        typer.Option(
            "--convert/--no-convert", help="Turn PDFs into JPGs (needs `uv sync --extra swpc`)."
        ),
    ] = True,
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=1, help="Only the first N drawings of the year (by time)."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            "-n",
            help="Read the listing and show what would be downloaded; save nothing.",
        ),
    ] = False,
    delay: DelayOpt = swpc.DEFAULT_DELAY,
    json_out: JsonOpt = False,
) -> None:
    """Download the drawings of a year as boul_neutl_fd_YYYYMMDD_HHMM.jpg.

    Reads the NGDC index of each month (twelve requests), then fetches every drawing that is
    not already in --out. Interrupted downloads resume, finished files are skipped, so re-running
    is safe. A drawing that the server has only as PDF is rendered to JPG (first page) and the PDF
    is deleted; --no-convert keeps the PDF. One failing file does not stop the others (exit 1 at
    the end). Requests are spaced by --delay and identify as chasm-cli, nothing else.
    """
    guard_output("--out", out_dir)
    con = console_for(json_out, console)
    client, found, throttle = _year_listing(year, delay)
    with closing(client):
        selected = found[:limit] if limit else found
        todo = [d for d in selected if not swpc.is_present(out_dir, d, convert)]
        skipped = len(selected) - len(todo)
        con.print(
            f"{len(selected)} drawing(s) in {year}: {len(todo)} to download, {skipped} present"
            f" -> {out_dir.resolve()}"
        )
        todo_names = {d.name for d in todo}
        planned = [
            {"name": d.name, "status": "planned" if d.name in todo_names else "skipped"}
            for d in selected
        ]

        def summary(items: list[dict[str, Any]], downloaded: int, failed: int) -> dict[str, Any]:
            return {
                "year": year,
                "outDir": str(out_dir.resolve()),
                "convert": convert,
                "dryRun": dry_run,
                "limit": limit,
                "found": len(found),
                "selected": len(selected),
                "toDownload": len(todo),
                "skipped": skipped,
                "downloaded": downloaded,
                "failed": failed,
                "items": items,
            }

        if dry_run:
            if json_out:
                emit_json("swpc download", summary(planned, 0, 0), [f"{_hint(year)} --limit 3"])
                return
            for d in todo[:20]:
                con.print(f"  {d.name}")
            if len(todo) > 20:
                con.print(f"  ... and {len(todo) - 20} more")
            return

        if convert and any(d.ext == "pdf" for d in todo):
            try:
                swpc.require_pdf_support()
            except swpc.SwpcError as exc:
                raise fail(str(exc)) from exc

        results: list[swpc.DrawingResult] = []
        with _progress(con) as progress:
            task = progress.add_task("drawings", total=len(todo))
            for result in swpc.download_drawings(
                client, todo, out_dir, convert=convert, throttle=throttle
            ):
                results.append(result)
                progress.advance(task)

    failed = [r for r in results if r.status == "failed"]
    items = [d for d in planned if d["status"] == "skipped"] + [
        {
            "name": r.drawing.name,
            "status": r.status,
            "error": strip_control(r.error) if r.error else None,
        }
        for r in results
    ]
    if json_out:
        emit_json(
            "swpc download",
            summary(items, len(results) - len(failed), len(failed)),
            [f"chasm sdo plan --year {year} --drawings {out_dir}"],
        )
    for r in failed:
        error(f"failed: {r.drawing.name}: {r.error}")
    if failed:
        raise fail(f"{len(failed)} drawing(s) failed; re-run to retry.")
    if not json_out:
        con.print("[green]Done.[/green]")
