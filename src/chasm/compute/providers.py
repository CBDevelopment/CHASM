"""Which compute provider `chasm job` talks to.

Providers register a lazy factory here; `chasm job` never imports a provider module itself. To add
one (e.g. Slurm): implement `ComputeBackend` (see `base`), add an entry to `_FACTORIES`, and give
it a `chasm <provider>` command group for its provider-specific setup.
"""

import os
from collections.abc import Callable

from chasm.compute.base import ComputeError, LaunchBackend

ENV_PROVIDER = "CHASM_PROVIDER"
DEFAULT_PROVIDER = "runpod"


class UnknownProviderError(ComputeError):
    """The requested provider is not registered (a usage error, exit 2)."""


def _runpod() -> LaunchBackend:
    from chasm.compute.runpod.backend import make_backend  # needs the `gpu` extra (boto3)

    return make_backend()


def _slurm() -> LaunchBackend:
    raise ComputeError("The slurm provider is not implemented yet. Registered: runpod.")


_FACTORIES: dict[str, Callable[[], LaunchBackend]] = {"runpod": _runpod, "slurm": _slurm}
# Names that exist but do nothing yet; listed separately so errors only advertise working ones.
_PLANNED = frozenset({"slurm"})


def registered() -> list[str]:
    """Providers that work today."""
    return sorted(n for n in _FACTORIES if n not in _PLANNED)


def default_provider() -> str:
    return os.environ.get(ENV_PROVIDER, "").strip() or DEFAULT_PROVIDER


def resolve_name(name: str | None) -> str:
    """`--provider`, else $CHASM_PROVIDER, else runpod. Raises `UnknownProviderError`."""
    chosen = (name or default_provider()).strip().lower()
    if chosen not in _FACTORIES:
        raise UnknownProviderError(
            f"Unknown provider {chosen!r}. Registered providers: {', '.join(registered())}."
        )
    return chosen


def get_backend(name: str | None = None) -> LaunchBackend:
    """Build the backend for `name` (default per `resolve_name`)."""
    return _FACTORIES[resolve_name(name)]()
