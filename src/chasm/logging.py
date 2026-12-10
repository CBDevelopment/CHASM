"""Logging setup shared by all commands."""

import logging

from rich.console import Console
from rich.logging import RichHandler


def configure_logging(verbosity: int = 0, *, quiet: bool = False) -> None:
    """Configure root logging. -v → INFO, -vv → DEBUG, --quiet → ERROR only."""
    if quiet:
        level = logging.ERROR
    else:
        level = {0: logging.WARNING, 1: logging.INFO}.get(verbosity, logging.DEBUG)

    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[
            RichHandler(
                console=Console(stderr=True), rich_tracebacks=True, show_path=verbosity >= 2
            )
        ],
        force=True,
    )
