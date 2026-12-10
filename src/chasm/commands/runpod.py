"""`chasm runpod` - Runpod-specific commands: GPU catalog, network volumes, uploads, setup.

Provider-neutral job commands (submit, status, logs, download, cancel) live in `chasm job`. This
group holds what only makes sense for Runpod: the GPU catalog and the network volume that holds
data, checkpoints and job output.

Everything that came from the Runpod API or the volume is untrusted text: it goes through
`safe_text` / `strip_control` before it reaches the terminal.
"""

import os
import shlex
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.table import Table

from chasm import ui as _ui
from chasm.commands import job as job_cmd
from chasm.commands import runpod_setup
from chasm.commands.job import Cloud, CloudOpt
from chasm.commands.runpod_volume import create_volume_audited, ensure_creation_allowed
from chasm.compute import ComputeError, remote_sam
from chasm.ui import (
    JsonOpt,
    confirm_or_fail,
    console_for,
    emit_json,
    fail,
    help_when_bare,
    human_size,
    safe_text,
    strip_control,
    warn,
)
from chasm.ui import out as console

if TYPE_CHECKING:  # the runtime import needs the optional `gpu` extra (boto3)
    from chasm.compute.runpod.api import RunpodApi
    from chasm.compute.runpod.backend import RunpodBackend

app = typer.Typer(help="Runpod-specific commands: GPUs, network volumes, uploads, setup.")


@app.callback(invoke_without_command=True)
def _group(ctx: typer.Context) -> None:
    help_when_bare(ctx)


app.command("setup")(runpod_setup.setup)


def _backend() -> "RunpodBackend":
    """The Runpod backend (these commands are Runpod-only, whatever $CHASM_PROVIDER says)."""
    return job_cmd.get_backend("runpod")  # type: ignore[return-value]


def _rentable(offer_id: str, price: float | None, availability: str | None) -> bool:
    """Priced, in stock somewhere, and not a placeholder row."""
    return bool(
        price and price > 0 and offer_id != "unknown" and availability not in (None, "NONE")
    )


@app.command("gpus")
def list_gpus(
    cloud: CloudOpt = Cloud.SECURE,
    min_vram: Annotated[int, typer.Option(help="Only GPUs with at least this many GB.")] = 0,
    show_all: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Include GPUs that are out of stock or unavailable in your volume's region.",
        ),
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """List the GPUs you can rent for your volume's region, cheapest first.

    By default only GPUs that are in stock in your volume's datacenter are shown; use --all
    for the whole catalog.
    """
    backend = _backend()
    dc = backend.config.datacenter
    try:
        offers = backend.gpu_offers(cloud=cloud.value)
    except ComputeError as exc:
        raise fail(str(exc)) from exc
    shown = []
    for o in offers:
        if o.memory_gb < min_vram or o.price is None:
            continue
        in_dc = o.datacenters.get(dc, "")
        if not show_all and not (
            _rentable(o.id, o.price, o.availability) and in_dc not in ("", "NONE")
        ):
            continue
        shown.append((o, in_dc))
    if not shown:
        warn(
            f"No GPUs are in stock in {dc} right now (matching your filters). "
            "Try --all, or check back later."
        )
    if json_out:
        emit_json(
            "runpod gpus",
            {
                "cloud": cloud.value,
                "datacenter": strip_control(dc),
                "scope": "all" if show_all else "inStock",
                "gpus": [
                    {
                        "id": strip_control(o.id),
                        "name": strip_control(o.name),
                        "memoryGb": o.memory_gb,
                        "pricePerHour": o.price,
                        "availability": strip_control(o.availability) if o.availability else None,
                        "datacenterAvailability": strip_control(in_dc) if in_dc else None,
                    }
                    for o, in_dc in shown
                ],
            },
            [f'chasm job submit -g "{strip_control(shown[0][0].id)}" --dry-run -- python -c pass']
            if shown
            else [],
        )
        return
    if not shown:
        return
    scope = "whole catalog" if show_all else f"in stock in {dc}"
    table = Table(title=f"GPU types ({cloud.value}, {scope})")
    for col in ("id (use with --gpu)", "VRAM", "$/hr", "availability", f"in {dc}"):
        table.add_column(col, justify="left" if col.startswith("id") else "right")
    for o, in_dc in shown:
        table.add_row(
            safe_text(o.id),
            f"{o.memory_gb} GB",
            f"{o.price:.2f}" if o.price is not None else "-",
            safe_text(o.availability or "-"),
            safe_text(in_dc) if in_dc else "[dim]none[/dim]",
        )
    console.print(table)


# ---- data on the volume: upload, ship ------------------------------------------------------


@dataclass
class _Source:
    """One thing `runpod upload` was asked to copy and where it will land."""

    path: Path
    dest: str  # key (file) or key prefix (folder) on the volume
    files: int
    size: int
    is_dir: bool


def _scan_source(path: Path, prefix: str) -> _Source:
    name = path.resolve().name
    dest = f"{prefix}/{name}" if prefix else name
    if path.is_dir():
        sizes = [p.stat().st_size for p in path.rglob("*") if p.is_file()]
        return _Source(path, dest, len(sizes), sum(sizes), True)
    return _Source(path, dest, 1, path.stat().st_size, False)


def _upload_summary_table(sources: list[_Source], title: str) -> Table:
    table = Table(title=title)
    table.add_column("source")
    table.add_column("-> on the volume")
    table.add_column("files", justify="right")
    table.add_column("size", justify="right")
    for s in sources:
        table.add_row(
            safe_text(str(s.path)),
            safe_text(s.dest + ("/" if s.is_dir else "")),
            str(s.files),
            human_size(s.size),
        )
    return table


@app.command()
def upload(
    sources: Annotated[
        list[Path],
        typer.Argument(
            exists=True,
            help="Files or folders. A folder keeps its name under --to (like `cp -r SRC DEST/`).",
        ),
    ],
    to: Annotated[str, typer.Option("--to", help="Folder on the volume to copy into.")] = "data/",
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-upload files even when the volume has the same size."),
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show what would be copied; upload nothing.")
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """Copy files or folders to the network volume (so pods can read them).

    Files already on the volume with the same size are skipped, so re-running after an
    interruption only sends what is missing (a size match is a cheap check, not a content
    hash: use --force after editing a file in place). Needs the S3 keys (see `chasm runpod
    --help`); the volume must be in a datacenter that has Runpod's S3 API.
    """
    from chasm.compute.paths import clean_prefix

    try:
        prefix = clean_prefix(to)
    except ComputeError as exc:
        raise fail(str(exc), 2) from exc
    planned = [_scan_source(p, prefix) for p in sources]
    files = sum(s.files for s in planned)
    total = sum(s.size for s in planned)
    if files == 0:
        raise fail("Nothing to upload: the folders are empty.")
    con = console_for(json_out, console)
    con.print(_upload_summary_table(planned, "Upload"))
    con.print(f"{files} file(s), {human_size(total)} in total.")
    data: dict[str, Any] = {
        "dryRun": dry_run,
        "prefix": prefix,
        "force": force,
        "sources": [
            {"source": str(s.path), "destination": s.dest, "files": s.files, "sizeBytes": s.size}
            for s in planned
        ],
        "files": files,
        "totalBytes": total,
        "uploaded": 0,
        "skipped": 0,
        "bytesUploaded": 0,
        "bytesSkipped": 0,
    }
    steps = ["chasm job submit --dry-run -- ls /workspace"]
    if dry_run:
        con.print("[dim]Dry run: nothing was uploaded.[/dim]")
        if json_out:
            emit_json("runpod upload", data, steps)
        return

    backend = _backend()
    try:
        with _ui.download_progress(con) as progress:
            task = progress.add_task("Uploading", total=total)

            def advance(n: int) -> None:
                progress.advance(task, n)

            for s in planned:
                if s.is_dir:
                    result = backend.upload_dir(s.path, s.dest, force=force, on_progress=advance)
                    data["uploaded"] += result.uploaded
                    data["skipped"] += result.skipped
                    data["bytesUploaded"] += result.bytes_uploaded
                    data["bytesSkipped"] += result.bytes_skipped
                else:
                    outcome = backend.upload_file(s.path, s.dest, force=force, on_progress=advance)
                    key = "uploaded" if outcome == "uploaded" else "skipped"
                    data[key] += 1
                    data["bytesUploaded" if key == "uploaded" else "bytesSkipped"] += s.size
    except (ComputeError, OSError) as exc:
        raise fail(
            f"Upload stopped: {exc}. Re-run to continue; finished files are skipped."
        ) from exc
    con.print(
        f"[green]{data['uploaded']} uploaded ({human_size(data['bytesUploaded'])}), "
        f"{data['skipped']} already there.[/green]"
    )
    if json_out:
        emit_json("runpod upload", data, steps)


@contextmanager
def built_wheel(
    project: Path | None,
    con: Any,
    describe: Callable[[Path], "remote_sam.Wheel"] | None = None,
) -> Iterator["remote_sam.Wheel"]:
    """Build chasm's wheel into a temp folder and describe it; the folder is removed after.

    `describe` picks the lean extra the pod installs (default: SAM's `remote-sam`)."""
    try:
        root = remote_sam.find_project_root(project)
        with tempfile.TemporaryDirectory(prefix="chasm-wheel-") as tmp:
            with con.status("Building wheel..."):
                path = remote_sam.build_wheel(root, Path(tmp))
            yield (describe or remote_sam.describe_wheel)(path)
    except ComputeError as exc:
        raise fail(str(exc)) from exc


def wheel_data(wheel: "remote_sam.Wheel", status: str) -> dict[str, Any]:
    return {
        "wheel": wheel.path.name,
        "sizeBytes": wheel.size,
        "sha8": wheel.sha8,
        "key": wheel.key,
        "status": status,
        "requirement": wheel.requirement,
    }


ProjectOpt = Annotated[
    Path | None,
    typer.Option(
        "--project", file_okay=False, help="chasm source checkout (default: found from here)."
    ),
]


@app.command()
def ship(
    project: ProjectOpt = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Build the wheel and show the plan; upload nothing.")
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """Build chasm's wheel from this checkout and put it on the volume for pods to install.

    The wheel lives at wheels/<sha8>/<file>.whl (sha8 = its hash), so shipping unchanged code
    uploads nothing. Prints the `--install` requirement to give `chasm job submit`. No GitHub
    token is needed.
    """
    con = console_for(json_out, console)
    with built_wheel(project, con) as wheel:
        status = "dry-run"
        if not dry_run:
            backend = _backend()
            try:
                status = remote_sam.ship_wheel(backend, wheel)
            except (ComputeError, OSError) as exc:
                raise fail(str(exc)) from exc
        data = {"dryRun": dry_run, **wheel_data(wheel, status)}
    verb = {"dry-run": "Would ship", "uploaded": "Uploaded", "skipped": "Already on the volume:"}
    con.print(
        f"{verb[status]} {safe_text(wheel.path.name)} ({human_size(wheel.size)}) "
        f"as {safe_text(wheel.key)}",
        highlight=False,
    )
    con.print("Install it on a pod with:")
    con.print(f"  --install {shlex.quote(wheel.requirement)}", markup=False, highlight=False)
    con.print(
        f"  (or CHASM_GPU_INSTALL={shlex.quote(wheel.requirement)})", markup=False, highlight=False
    )
    if json_out:
        emit_json("runpod ship", data, ["chasm job submit --dry-run -- chasm --help"])


# ---- network volumes ----------------------------------------------------------------------

# Runpod bills network volumes by size per month (about $0.07/GB-month under 1 TB at the time of
# writing, https://docs.runpod.io/storage/network-volumes). Shown as an estimate only.
VOLUME_PRICE_PER_GB_MONTH = 0.07
MIN_VOLUME_GB = 10  # POST /network-volumes `size` minimum in the OpenAPI spec
MAX_VOLUME_GB = 4096

volume_app = typer.Typer(help="Network volumes (list, create).")
app.add_typer(volume_app, name="volume")


@volume_app.callback(invoke_without_command=True)
def _volume_group(ctx: typer.Context) -> None:
    help_when_bare(ctx)


def _api() -> "RunpodApi":
    from chasm.compute.runpod.api import RunpodApi, make_client
    from chasm.compute.runpod.config import load_api_key

    try:
        return RunpodApi(load_api_key(), client=make_client())
    except ComputeError as exc:
        raise fail(str(exc)) from exc


@volume_app.command("list")
def volume_list(json_out: JsonOpt = False) -> None:
    """List your network volumes, and whether chasm can use each one (S3 API available)."""
    from chasm.compute.runpod.config import ENV_VOLUME_ID, s3_supported

    api = _api()
    try:
        volumes = api.list_volumes()
    except ComputeError as exc:
        raise fail(str(exc)) from exc
    finally:
        api.close()
    configured = os.environ.get(ENV_VOLUME_ID, "").strip()
    if json_out:
        emit_json(
            "runpod volume list",
            {
                "volumes": [
                    {
                        "id": strip_control(v.id),
                        "name": strip_control(v.name),
                        "sizeGb": v.size_gb,
                        "datacenter": strip_control(v.datacenter),
                        "type": strip_control(v.type) if v.type else None,
                        "s3Supported": s3_supported(v.datacenter),
                        "configured": v.id == configured,
                    }
                    for v in volumes
                ]
            },
            ["chasm runpod volume create --name chasm --size 10 --datacenter EU-RO-1 --dry-run"],
        )
        return
    if not volumes:
        console.print("No network volumes. Create one with `chasm runpod volume create`.")
        return
    table = Table(title="Network volumes")
    for col in ("id", "name", "size", "datacenter", "chasm can use it"):
        table.add_column(col)
    for v in volumes:
        usable = s3_supported(v.datacenter)
        table.add_row(
            safe_text(v.id) + (" (selected)" if v.id == configured else ""),
            safe_text(v.name),
            f"{v.size_gb} GB",
            safe_text(v.datacenter),
            "[green]yes[/green]" if usable else "[red]no: no S3 API in this datacenter[/red]",
        )
    console.print(table)
    if any(not s3_supported(v.datacenter) for v in volumes):
        warn(
            "Volumes in datacenters without Runpod's S3 API can still be mounted by pods, but "
            "chasm can't upload to them or fetch results from them."
        )


volume_app.command("ls", hidden=True)(volume_list)  # old name, kept for scripts


@volume_app.command("create")
def volume_create(
    name: Annotated[str, typer.Option("--name", help="Label for the volume.")],
    size: Annotated[
        int,
        typer.Option(
            "--size", min=MIN_VOLUME_GB, max=MAX_VOLUME_GB, help="Size in GB (10 is the minimum)."
        ),
    ],
    datacenter: Annotated[
        str, typer.Option("--datacenter", help="Datacenter id, e.g. EU-RO-1 (needs S3 support).")
    ],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask first.")] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show the cost estimate; create nothing.")
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """Create a network volume. It is billed monthly by size until you delete it.

    Only datacenters with Runpod's S3 API are accepted (otherwise `runpod upload` and downloading
    results could not work). Blocked by the GPU killswitch like any spending command; every
    creation is recorded in the audit log.
    """
    from chasm.compute.runpod.config import S3_DATACENTERS, s3_supported, s3_unsupported_message

    dc = datacenter.strip()
    if not s3_supported(dc):
        raise fail(s3_unsupported_message(dc), 2)
    dc = dc.upper()
    monthly = size * VOLUME_PRICE_PER_GB_MONTH
    con = console_for(json_out, console)
    table = Table(show_header=False, title="New network volume")
    for label, value in (
        ("name", safe_text(name)),
        ("size", f"{size} GB"),
        ("datacenter", dc),
        (
            "cost",
            f"about ${monthly:.2f}/month (estimate at ${VOLUME_PRICE_PER_GB_MONTH:.2f}/GB-month; "
            "billed until the volume is deleted)",
        ),
    ):
        table.add_row(label, value)
    con.print(table)
    data: dict[str, Any] = {
        "dryRun": dry_run,
        "created": False,
        "name": strip_control(name),
        "sizeGb": size,
        "datacenter": dc,
        "estimatedMonthlyCost": round(monthly, 2),
        "id": None,
        "env": None,
    }
    if dry_run:
        if json_out:
            emit_json("runpod volume create", data, [])
        return
    assert dc in S3_DATACENTERS
    ensure_creation_allowed()
    confirm_or_fail(f"Create this volume (about ${monthly:.2f}/month)?", yes, json_mode=json_out)
    created = create_volume_audited(name, size, dc, monthly, _api)
    env = {"CHASM_RUNPOD_VOLUME_ID": created.id, "CHASM_RUNPOD_DATACENTER": created.datacenter}
    con.print(f"[green]Created volume {safe_text(created.id)} in {safe_text(dc)}.[/green]")
    con.print("Set these, then create S3 API keys in the Runpod console (Credentials page):")
    for key, value in env.items():
        con.print(f"  {key}={value}", markup=False, highlight=False)
    if json_out:
        emit_json(
            "runpod volume create",
            {**data, "created": True, "id": strip_control(created.id), "env": env},
            ["chasm runpod volume list"],
        )
