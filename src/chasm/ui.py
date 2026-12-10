"""Terminal helpers shared by command modules.

Conventions (see the chasm-cli skill): results go to `out` (stdout); errors, warnings and
anything diagnostic go to `err` (stderr). Text that came from a remote source (a pod, the Runpod
API, a file on the volume) must pass through `safe_text` before it is printed through rich.
"""

import json
import os
import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from chasm.contract import SCHEMA_VERSION
from chasm.data.guard import WriteIntoDataError, ensure_outside_data
from chasm.secrets import redact

out = Console()  # stdout: results and tables
err = Console(stderr=True)  # stderr: errors, warnings, usage problems
quiet = Console(quiet=True)  # swallows everything: stands in for `out` under --json

JsonOpt = Annotated[
    bool,
    typer.Option(
        "--json",
        help="Machine-readable output: exactly one JSON document on stdout (never prompts).",
        envvar="CHASM_JSON",
    ),
]

# CSI sequences, OSC sequences, then any other two-byte escape.
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b.")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")  # keeps \n and \t


def strip_control(value: str) -> str:
    """Remove terminal escape sequences and control characters (keeps newline and tab)."""
    return _CONTROL.sub("", _ANSI.sub("", value))


def printable(value: str, con: Console | None = None) -> str:
    """Make text encodable for the console (a Windows cp1252 console cannot show progress-bar
    glyphs; replace what it cannot show instead of crashing)."""
    encoding = (con or out).encoding or "utf-8"
    return value.encode(encoding, "replace").decode(encoding)


def safe_text(value: str) -> str:
    """Make text safe to print through rich: no escapes, no markup, no secrets.

    Control characters are stripped before redacting so a secret cannot be hidden by splitting
    it with an escape sequence. Characters the console cannot encode are replaced.
    """
    return printable(escape(redact(strip_control(value))))


def error(message: str) -> None:
    """Print an error line to stderr without exiting (e.g. one failure among many)."""
    err.print(f"[red]{safe_text(message)}[/red]")


def fail(message: str, code: int = 1) -> typer.Exit:
    """Print an error to stderr and return the `Exit` to raise: `raise fail("...")`."""
    error(message)
    return typer.Exit(code)


def guard_output(option: str, path: Path, *data_dirs: Path | None) -> None:
    """Usage error (exit 2) when `path`, the value of `option`, is inside a data folder.

    Checks the command's own data folder(s), `$CHASM_TRAIN_DATA_DIR` and `./data`. Every
    command that writes a file calls this on each output path before it writes anything.
    """
    env = os.environ.get("CHASM_TRAIN_DATA_DIR")
    dirs = [d for d in (*data_dirs, Path(env) if env else None) if d is not None]
    try:
        ensure_outside_data(path, *dirs)
    except WriteIntoDataError as exc:
        raise fail(
            f"{option} {path} is inside the data folder {exc.data_dir}. chasm never writes "
            "there (only `chasm zenodo download` does). Use a folder under processed_data/, "
            "e.g. processed_data/<name>.",
            2,
        ) from exc


def warn(message: str) -> None:
    """Print a warning to stderr."""
    err.print(f"[yellow]{safe_text(message)}[/yellow]")


def help_when_bare(ctx: typer.Context) -> None:
    """Group callback: a bare invocation is a help request (stdout, exit 0), not an error."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit(0)


def is_interactive() -> bool:
    """True when both stdin and stdout are a terminal (a person can answer a prompt)."""
    return sys.stdin.isatty() and sys.stdout.isatty()


def confirm_or_fail(prompt: str, yes: bool, *, json_mode: bool = False) -> None:
    """Ask for confirmation, but never block a non-interactive run: fail with the fix instead.

    A `--json` run never prompts (the prompt would corrupt the one JSON document on stdout).
    """
    if yes:
        return
    if json_mode:
        raise fail("--json never prompts: pass --yes to proceed")
    if not is_interactive():
        raise fail("Not a terminal: pass --yes to proceed without a prompt")
    typer.confirm(prompt, abort=True)


def console_for(json_mode: bool, console: Console = out) -> Console:
    """The console a command should print human output to: `quiet` under --json."""
    return quiet if json_mode else console


def iso(moment: datetime | None) -> str | None:
    """ISO-8601 UTC with a Z suffix (`2026-12-09T01:43:00Z`), or None."""
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def emit_json(command: str, data: dict[str, Any], next_steps: Sequence[str] = ()) -> None:
    """Write the one JSON document a `--json` run produces: version, command, data, nextSteps.

    Keys are camelCase; times are `iso()` strings. Field names per command are defined in
    `chasm.contract` and checked against real output by tests/test_json_contract.py.
    """
    doc = {
        "schemaVersion": SCHEMA_VERSION,
        "command": command,
        "data": data,
        "nextSteps": list(next_steps),
    }
    typer.echo(redact(json.dumps(doc, indent=2)))  # no document may carry a secret


def human_size(n: float) -> str:
    """Format a byte count in decimal units, e.g. `375.0 MB` (as the Hub and Zenodo show sizes)."""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000:
            return f"{n:.1f} {unit}" if unit != "B" else f"{n:.0f} B"
        n /= 1000
    return f"{n:.1f} TB"


def download_progress(console: Console) -> Progress:
    """The standard progress bar for downloads."""
    return Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
    )
