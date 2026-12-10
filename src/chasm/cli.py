"""Command-line entry point.

Add new command groups in `chasm/commands/` and register them below with
`app.add_typer(...)`, or add top-level commands directly with `@app.command()`.
"""

from typing import Annotated

import typer

from chasm import __version__, contract
from chasm.commands import gui, hf, job, prep, runpod, sam, sdo, swpc, train, zenodo
from chasm.logging import configure_logging
from chasm.secrets import install_log_redaction
from chasm.settings import load_env_file
from chasm.ui import emit_json, fail, help_when_bare, out

app = typer.Typer(
    name="chasm",
    help="CHASM 2026 research utilities.",
    rich_markup_mode="rich",
    context_settings={"help_option_names": ["-h", "--help"]},
)
app.add_typer(zenodo.app, name="zenodo")
app.add_typer(hf.app, name="hf")
app.add_typer(sam.app, name="sam")
app.add_typer(job.app, name="job")
app.add_typer(runpod.app, name="runpod")
app.add_typer(train.app, name="train")
app.add_typer(prep.app, name="prep")
app.add_typer(swpc.app, name="swpc")
app.add_typer(sdo.app, name="sdo")
app.command("gui")(gui.gui)


def _version_callback(value: bool) -> None:
    if value:
        out.print(f"chasm {__version__}")
        raise typer.Exit


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    verbose: Annotated[
        int,
        typer.Option("--verbose", "-v", count=True, help="Increase verbosity (-v, -vv)."),
    ] = 0,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Only show errors.")] = False,
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = None,
) -> None:
    """CHASM 2026 research utilities."""
    configure_logging(verbose, quiet=quiet)
    install_log_redaction()  # no log line may carry a secret
    load_env_file()  # ./.env fills in settings the shell did not set (never overrides)
    help_when_bare(ctx)


@app.command()
def schema(
    command: Annotated[
        list[str] | None,
        typer.Argument(
            metavar="COMMAND",
            help="A command path such as `job status`, or a group such as `job`. Omit for all.",
        ),
    ] = None,
) -> None:
    """Print the machine contract as JSON: every command, its flags, data fields and exit codes.

    Agents should read this instead of parsing --help. Exit 2 for an unknown command.
    """
    try:
        entries = contract.build_schema(typer.main.get_command(app), command)
    except KeyError:
        raise fail(
            f"Unknown command {' '.join(command or [])!r}. Run `chasm schema` for all of them.", 2
        ) from None
    emit_json(
        "schema",
        {
            "conventions": {
                "stdout": "with --json: exactly one document, only when the command ran",
                "failure": "a one-line message on stderr and a non-zero exit code (see each "
                "command's exitCodes); no document, except where a command lists an "
                "unsuccessful state as data (job status)",
            },
            "commands": entries,
        },
        ["chasm schema job status"],
    )
