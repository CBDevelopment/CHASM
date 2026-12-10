"""The one audited way to create a Runpod network volume (storage is spending).

`chasm runpod volume create` and the `chasm runpod setup` wizard both call this, so the
killswitch, the audit record (written before the call, finished after) and the error handling
exist exactly once. Raises `typer.Exit` after printing the reason to stderr, like a command.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

from chasm.commands import job as job_cmd
from chasm.compute import ComputeError
from chasm.compute.audit import AuditError, killswitch_reason
from chasm.ui import fail

if TYPE_CHECKING:
    from chasm.compute.runpod.api import RunpodApi, VolumeInfo


def ensure_creation_allowed() -> None:
    """Refuse (exit 1) while the GPU killswitch is pulled: creating storage is spending."""
    if (reason := killswitch_reason()) is not None:
        raise fail(f"Creating volumes is disabled: {reason}")


def create_volume_audited(
    name: str,
    size_gb: int,
    datacenter: str,
    monthly_cost: float,
    api_factory: Callable[[], "RunpodApi"],
) -> "VolumeInfo":
    """Audit `pending`, create the volume, audit `created` or `failed`. Callers confirm first."""
    audit = job_cmd._audit()
    try:
        record_id = audit.begin(
            "runpod volume create",
            {
                "name": name,
                "sizeGb": size_gb,
                "datacenter": datacenter,
                "estimatedMonthlyCost": monthly_cost,
            },
        )
    except AuditError as exc:
        raise fail(f"{exc}. Not creating the volume without an audit record.") from exc
    api = api_factory()
    try:
        created = api.create_volume(name, size_gb, datacenter)
    except ComputeError as exc:
        job_cmd._finish_audit(audit, record_id, "failed", {"error": str(exc)})
        raise fail(str(exc)) from exc
    finally:
        api.close()
    job_cmd._finish_audit(audit, record_id, "created", {"volumeId": created.id})
    return created
