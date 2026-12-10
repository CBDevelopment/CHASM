"""`chasm zenodo` — list and download files from a Zenodo record."""

import logging
import tarfile
import zipfile
from functools import partial
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer
from rich.table import Table

from chasm import zenodo
from chasm.ui import (
    JsonOpt,
    confirm_or_fail,
    console_for,
    download_progress,
    emit_json,
    error,
    fail,
    help_when_bare,
    human_size,
    out,
    strip_control,
)

log = logging.getLogger(__name__)
console = out

app = typer.Typer(help="List and download files from a Zenodo record.")


@app.callback(invoke_without_command=True)
def _group(ctx: typer.Context) -> None:
    help_when_bare(ctx)


RecordOpt = Annotated[
    str,
    typer.Option("--record", "-r", help="Zenodo record ID.", envvar="CHASM_ZENODO_RECORD"),
]


def _fetch(client: httpx.Client, record_id: str) -> zenodo.Record:
    try:
        return zenodo.fetch_record(client, record_id)
    except (zenodo.ZenodoError, httpx.HTTPError) as exc:
        raise fail(f"Could not fetch record {record_id}: {exc}") from exc


@app.command("list")
def list_files(record: RecordOpt = zenodo.DEFAULT_RECORD, json_out: JsonOpt = False) -> None:
    """List the files in the record."""
    with zenodo.make_client() as client:
        rec = _fetch(client, record)

    if json_out:
        files = sorted(rec.files, key=lambda f: f.key)
        emit_json(
            "zenodo list",
            {
                "recordId": rec.id,
                "title": strip_control(rec.title),
                "files": [
                    {
                        "name": strip_control(f.key),
                        "sizeBytes": f.size,
                        "checksum": strip_control(f.checksum),
                    }
                    for f in files
                ],
                "totalBytes": sum(f.size for f in rec.files),
            },
            [f"chasm zenodo download {strip_control(files[0].key)}"] if files else [],
        )
        return

    table = Table(title=f"{rec.title}  (record {rec.id})")
    table.add_column("file")
    table.add_column("size", justify="right")
    for f in sorted(rec.files, key=lambda f: f.key):
        table.add_row(f.key, human_size(f.size))
    console.print(table)
    console.print(f"{len(rec.files)} files, {human_size(sum(f.size for f in rec.files))} total")


@app.command()
def download(
    files: Annotated[
        list[str] | None,
        typer.Argument(
            help="File names or glob patterns, e.g. 'README.md' '*.txt'. Omit for all files."
        ),
    ] = None,
    out: Annotated[
        Path, typer.Option("--out", "-o", file_okay=False, help="Destination directory.")
    ] = Path("data"),
    extract: Annotated[
        bool, typer.Option("--extract/--no-extract", help="Extract archives after downloading.")
    ] = True,
    verify: Annotated[
        bool, typer.Option("--verify/--no-verify", help="Check MD5 checksums.")
    ] = True,
    recheck: Annotated[
        bool,
        typer.Option(
            "--recheck", help="Re-hash existing files even if unchanged since last check."
        ),
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Don't ask before downloading everything.")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", "-n", help="Show what would be downloaded.")
    ] = False,
    record: RecordOpt = zenodo.DEFAULT_RECORD,
    json_out: JsonOpt = False,
) -> None:
    """Download files from the record (all of them if none are named).

    Archives are extracted into the output directory. Re-running skips files already
    downloaded and archives already extracted, and resumes interrupted downloads.
    """
    con = console_for(json_out, console)
    skipped: list[str] = []
    downloaded: list[str] = []
    extracted: list[str] = []

    with zenodo.make_client() as client:
        rec = _fetch(client, record)
        try:
            selected = zenodo.select_files(rec.files, files) if files else rec.files
        except zenodo.ZenodoError as exc:
            raise fail(str(exc)) from exc

        todo: list[zenodo.RecordFile] = []
        for rf in selected:
            if zenodo.is_complete(out / rf.key, rf, recheck=recheck):
                con.print(f"[dim]skip: {rf.key} already present[/dim]")
                skipped.append(rf.key)
            else:
                todo.append(rf)

        total = sum(rf.size for rf in todo)
        con.print(f"{len(todo)} file(s) to download, {human_size(total)} -> {out.resolve()}")

        def summary(failed: list[str]) -> dict[str, Any]:
            return {
                "recordId": rec.id,
                "outDir": str(out.resolve()),
                "dryRun": dry_run,
                "pending": [{"name": rf.key, "sizeBytes": rf.size} for rf in todo],
                "downloaded": downloaded,
                "skipped": skipped,
                "extracted": extracted,
                "failed": failed,
            }

        if dry_run:
            if json_out:
                emit_json("zenodo download", summary([]), ["chasm zenodo list"])
                raise typer.Exit
            for rf in todo:
                con.print(f"  {rf.key}  ({human_size(rf.size)})")
            raise typer.Exit
        if todo and not files:
            confirm_or_fail(
                f"Download all {len(todo)} file(s) ({human_size(total)})?", yes, json_mode=json_out
            )

        failed: list[str] = []
        with download_progress(con) as progress:
            for rf in todo:
                task = progress.add_task(rf.key, total=rf.size)
                try:
                    zenodo.download_file(
                        client,
                        rf,
                        out,
                        verify=verify,
                        on_progress=partial(progress.advance, task),
                    )
                    downloaded.append(rf.key)
                except (zenodo.ZenodoError, httpx.HTTPError) as exc:
                    error(f"failed: {rf.key}: {exc}")
                    failed.append(rf.key)

    if extract:
        for rf in selected:
            path = out / rf.key
            if rf.key in failed or not zenodo.is_archive(path):
                continue
            if zenodo.is_extracted(path, rf):
                con.print(f"[dim]skip: {rf.key} already extracted[/dim]")
                continue
            try:
                with con.status(f"Extracting {rf.key}..."):
                    target = zenodo.extract(path, rf)
            except (zenodo.ZenodoError, OSError, tarfile.TarError, zipfile.BadZipFile) as exc:
                error(f"failed to extract {rf.key}: {exc}")
                failed.append(rf.key)
                continue
            con.print(f"[green]Extracted {rf.key} -> {target}[/green]")
            extracted.append(rf.key)

    if json_out:
        emit_json("zenodo download", summary(failed), ["chasm zenodo list"])
    if failed:
        raise fail(f"{len(failed)} file(s) failed; re-run to retry.")
    if not json_out:
        console.print("[green]Done.[/green]")
