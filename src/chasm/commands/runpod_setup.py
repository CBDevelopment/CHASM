"""`chasm runpod setup` — first-time Runpod setup: a checklist, or a wizard in a terminal.

Without a terminal (or with `--json`, `--no-input`, `CHASM_NO_INPUT=1`) it only looks: it prints
the checklist, never changes anything on Runpod, never asks for or stores a secret, and exits 0
when ready, 1 when something is unmet. `--write-env` appends the two non-secret settings (volume
id, datacenter) to `./.env`.

In a terminal it is a wizard (`runpod_wizard`): it does each unmet step with the user. This is the
ONLY place chasm writes secrets: only into `./.env` (or `$CHASM_ENV_FILE`), only after a hidden
prompt, a real check against Runpod and an explicit confirmation, and never prints them.
"""

import webbrowser
from pathlib import Path
from typing import Annotated

import typer

from chasm import ui
from chasm.commands.runpod_wizard import Wizard
from chasm.envfile import write_env
from chasm.settings import env_file_path
from chasm.setup import steps as setup_steps
from chasm.setup.steps import Context, Result, run_checks
from chasm.ui import (
    JsonOpt,
    confirm_or_fail,
    console_for,
    emit_json,
    fail,
    safe_text,
)

FIRST_TEST = "chasm sam process-swpc data/drawings --remote --year 2017 --limit 3 --dry-run"
MARKS = {
    "ok": "[green]ok[/green]     ",
    "missing": "[red]missing[/red]",
    "blocked": "[dim]blocked[/dim]",
}


def result_dict(result: Result) -> dict[str, object]:
    step = result.step
    return {
        "id": step.id,
        "title": step.title,
        "status": result.status.state,
        "detail": result.status.detail,
        "requires": step.requires,
        "required": step.required,
        "instructions": step.instructions,
        "fixCommand": step.fix_command,
        "costNote": step.cost_note,
    }


def _writable_settings(ctx: Context) -> dict[str, str]:
    """Non-secret settings worth saving: real values only, never placeholders."""
    block = setup_steps.env_block(ctx)
    wanted = (setup_steps.ENV_VOLUME_ID, setup_steps.ENV_DATACENTER)
    values: dict[str, str] = {}
    for line in block.splitlines():
        name, _, value = line.partition("=")
        if name in wanted and value and not value.startswith("<"):
            values[name] = value
    return values


def _write_env(path: Path, values: dict[str, str]) -> list[str]:
    """Append the missing `NAME=value` lines (non-secret only). Never edits existing lines."""
    return list(write_env(path, values, env={}).added)


def _open_browser(url: str) -> bool:
    """The wizard's browser opener (a module-level name so tests can replace it)."""
    return webbrowser.open(url)


def setup(
    write_env_flag: Annotated[
        bool,
        typer.Option(
            "--write-env",
            help="Append the non-secret settings (volume id, datacenter) to ./.env if absent. "
            "Never writes keys and never edits existing lines.",
        ),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Accept the default answer to every non-secret question (never supplies a "
            "secret, never skips confirming a secret write or a volume purchase).",
        ),
    ] = False,
    no_open: Annotated[
        bool,
        typer.Option("--no-open", help="Print console URLs instead of opening a browser."),
    ] = False,
    no_input: Annotated[
        bool,
        typer.Option(
            "--no-input",
            envvar="CHASM_NO_INPUT",
            help="Never prompt: print the read-only checklist even in a terminal.",
        ),
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """Set up Runpod: a guided wizard in a terminal, a read-only checklist otherwise.

    In a terminal (and without --json or --no-input) it walks the steps, skipping what is
    already fine, asking only what it cannot find out: hidden prompts for keys (checked before
    saving; written to ./.env only after you confirm), a volume, GPUs and a spending limit.
    Otherwise it prints the checklist: exit 0 when ready, 1 when something is unmet.
    """
    if not json_out and not no_input and ui.is_interactive() and not write_env_flag:
        wizard = Wizard(
            env_file_path() or Path(".env"),
            console_for(False),
            yes=yes,
            open_urls=not no_open,
            opener=_open_browser,
        )
        raise typer.Exit(wizard.run())
    console = console_for(json_out)
    ctx = Context()
    results = run_checks(ctx)
    ready = setup_steps.is_ready(results)
    block = setup_steps.env_block(ctx)
    written: list[str] = []

    if write_env_flag:
        path = env_file_path() or Path(".env")
        values = _writable_settings(ctx)
        if setup_steps.ENV_VOLUME_ID not in values:
            raise fail("Nothing to write yet: no volume id is known. Create the volume first.")
        confirm_or_fail(f"Append {', '.join(values)} to {path}?", yes, json_mode=json_out)
        written = _write_env(path, values)

    unmet = setup_steps.first_unmet(results)
    if ready:
        next_steps = [FIRST_TEST]
    elif unmet and unmet.step.fix_command:
        next_steps = [unmet.step.fix_command, "chasm runpod setup --json"]
    else:
        next_steps = ["chasm runpod setup --json"]

    if json_out:
        emit_json(
            "runpod setup",
            {
                "ready": ready,
                "steps": [result_dict(r) for r in results],
                "envBlock": block,
                "envWritten": written,
                "interactive": False,
            },
            next_steps,
        )
    else:
        console.print("[bold]Runpod setup[/bold]")
        for r in results:
            optional = "" if r.step.required else " (optional)"
            detail = f" [dim]{safe_text(r.status.detail)}[/dim]" if r.status.detail else ""
            console.print(f"  {MARKS[r.status.state]} {safe_text(r.step.title)}{optional}{detail}")
        if written:
            console.print(f"\nAdded to your .env: {', '.join(written)}")
        if unmet:
            who = "You (in the Runpod console)" if unmet.step.requires == "human" else "chasm"
            console.print(f"\n[bold]Next: {safe_text(unmet.step.title)}[/bold]  [dim]({who})[/dim]")
            console.print(safe_text(unmet.step.instructions))
            if unmet.step.fix_command:
                console.print(f"\n  {safe_text(unmet.step.fix_command)}")
            if unmet.step.cost_note:
                console.print(f"\n[dim]Cost: {safe_text(unmet.step.cost_note)}[/dim]")
            later = [
                r.step.id
                for r in results
                if r.step.required and r.step is not unmet.step and r.status.state != "ok"
            ]
            if later:
                console.print(f"\nStill to do after that: {', '.join(later)}")
            console.print("\nA ready-to-paste .env (fill in the <...> values yourself):\n")
            console.print(safe_text(block), highlight=False)
            console.print("Then run `chasm runpod setup` again.")
        else:
            console.print(
                "\n[green]Ready.[/green] First safe test (shows the plan, spends nothing):"
            )
            console.print(f"\n  {FIRST_TEST}")

    if not ready:
        raise typer.Exit(1)
