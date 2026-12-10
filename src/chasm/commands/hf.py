"""`chasm hf` — list and download the CHASM-SWPC data and models from Hugging Face."""

import logging
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.table import Table

from chasm import hf
from chasm.ui import (
    JsonOpt,
    confirm_or_fail,
    console_for,
    emit_json,
    fail,
    help_when_bare,
    human_size,
    out,
    strip_control,
)

log = logging.getLogger(__name__)

app = typer.Typer(help="Get the CHASM-SWPC data and models from Hugging Face.")


@app.callback(invoke_without_command=True)
def _group(ctx: typer.Context) -> None:
    help_when_bare(ctx)


RepoOpt = Annotated[
    str,
    typer.Option("--repo", "-r", help="Dataset repo on the Hub.", envvar="CHASM_HF_REPO"),
]
RevisionOpt = Annotated[
    str | None,
    typer.Option("--revision", help="Branch, tag or commit to read (default: the main branch)."),
]


def _make_hub() -> hf.Hub:
    try:
        return hf.make_hub()
    except hf.HubUnavailableError as exc:
        raise fail(str(exc)) from exc


def _groups(only: list[str] | None) -> tuple[str, ...]:
    chosen = tuple(only or ())
    bad = [g for g in chosen if g not in hf.GROUPS]
    if bad:
        raise fail(f"Unknown group(s) {', '.join(bad)}. Choose from: {', '.join(hf.GROUPS)}", 2)
    return chosen


@app.command("list")
def list_files(
    repo: RepoOpt = hf.DATASET_REPO,
    revision: RevisionOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """List the groups of files in the dataset repo, with sizes."""
    hub = _make_hub()
    try:
        files = hub.list_files(repo, "dataset", revision)
    except hf.HubError as exc:
        raise fail(str(exc)) from exc
    sizes: dict[str, list[int]] = {}
    for f in files:
        # parquet/ is the table `load_dataset` reads; the CLI does not need it
        group = hf.group_of(f.path) or ("parquet" if f.path.startswith("parquet/") else "other")
        sizes.setdefault(group, []).append(f.size)
    groups = [
        {"name": name, "files": len(v), "sizeBytes": sum(v)} for name, v in sorted(sizes.items())
    ]
    if json_out:
        emit_json(
            "hf list",
            {"repo": repo, "groups": groups, "totalBytes": sum(f.size for f in files)},
            ["chasm hf download --only aia --dry-run"],
        )
        return
    table = Table(title=f"{repo} (dataset)")
    table.add_column("group")
    table.add_column("files", justify="right")
    table.add_column("size", justify="right")
    for g in groups:
        table.add_row(str(g["name"]), str(g["files"]), human_size(sum(sizes[str(g["name"])])))
    out.print(table)
    out.print(f"{len(files)} files, {human_size(sum(f.size for f in files))} total")


@app.command()
def download(
    only: Annotated[
        list[str] | None,
        typer.Option(
            "--only",
            help=f"Group to fetch (repeat for several): {', '.join(hf.GROUPS)}. Default: all.",
        ),
    ] = None,
    out_dir: Annotated[
        Path,
        typer.Option(
            "--out",
            "-o",
            file_okay=False,
            help="Destination folder; the Zenodo layout is recreated inside it.",
        ),
    ] = Path("data"),
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask before downloading.")] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", "-n", help="Show what would be downloaded.")
    ] = False,
    repo: RepoOpt = hf.DATASET_REPO,
    revision: RevisionOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Download the dataset (and models) from Hugging Face instead of Zenodo.

    The files land in the same layout as `chasm zenodo download`, so every other command works
    unchanged. Re-running skips files already present and resumes interrupted ones. Like
    `zenodo download`, this is the only other command allowed to write into the data folder.
    """
    con = console_for(json_out)
    chosen = _groups(only)
    srcs = hf.sources(chosen, repo)
    hub = _make_hub()
    try:
        plan = hf.plan(hub, srcs, out_dir, revision)
    except (hf.HubError, FileNotFoundError) as exc:
        raise fail(str(exc)) from exc
    pending = plan.pending

    def summary(failed: list[str]) -> dict[str, Any]:
        return {
            "repo": repo,
            "revision": revision,
            "outDir": str(out_dir.resolve()),
            "dryRun": dry_run,
            "groups": list(chosen) or list(hf.GROUPS),
            "totalFiles": len(plan.files),
            "pendingFiles": len(pending),
            "pendingBytes": plan.pending_bytes,
            "failed": failed,
        }

    con.print(
        f"{len(pending)} of {len(plan.files)} file(s) to download, "
        f"{human_size(plan.pending_bytes)} -> {out_dir.resolve()}"
    )
    if plan.replacing:
        con.print(
            "[yellow]Replaces folders already in the data folder (from another download): "
            f"{', '.join(plan.replacing)}.[/yellow]"
        )
    if dry_run:
        if json_out:
            emit_json("hf download", summary([]), ["chasm hf list"])
        return
    if not pending:
        if json_out:
            emit_json("hf download", summary([]), ["chasm train list"])
        else:
            con.print("[green]Nothing to do: everything is already there.[/green]")
        return
    confirm_or_fail(
        f"Download {len(pending)} file(s) ({human_size(plan.pending_bytes)})?",
        yes,
        json_mode=json_out,
    )
    try:
        missing = hf.run(
            hub,
            srcs,
            out_dir,
            revision,
            on_source=lambda s: con.print(f"Fetching {strip_control(s.repo_id)} ..."),
        )
    except hf.HubError as exc:
        raise fail(str(exc)) from exc
    failed = [f.local for f in missing]
    if json_out:
        emit_json("hf download", summary(failed), ["chasm train list"])
    if failed:
        raise fail(f"{len(failed)} file(s) missing or the wrong size; re-run to retry.")
    if not json_out:
        con.print("[green]Done.[/green]")
