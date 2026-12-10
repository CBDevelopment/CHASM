"""The interface every compute backend (Runpod, a Slurm cluster, ...) implements.

Jobs are fire-and-forget: `submit` returns immediately, the job runs without the caller's
machine, and everything the caller needs later (status, log, artifacts) is read back by job id.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable

from chasm.compute.spec import JobSpec, VolumeRef

ProgressCallback = Callable[[int], None]


class ComputeError(Exception):
    """Raised for API failures, bad configuration or unknown jobs."""


class JobState(StrEnum):
    PENDING = "pending"  # submitted, machine not running the job yet
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"  # nothing recorded yet, or the backend can't tell

    @property
    def finished(self) -> bool:
        return self in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED)


@dataclass(frozen=True)
class JobStatus:
    job_id: str
    state: JobState
    exit_code: int | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    machine_id: str | None = None  # e.g. the pod id
    hourly_cost: float | None = None
    detail: str | None = None
    phase: str | None = None  # "install" or "run": where a failed job stopped (if it says)
    max_hours: float | None = None  # the job's own time limit, as it recorded it


@dataclass(frozen=True)
class ReapItem:
    """A machine that should not exist any more, and why."""

    job_id: str
    machine_id: str
    machine_status: str
    reason: str
    hourly_cost: float | None = None


class ComputeBackend(Protocol):
    name: str

    def submit(self, spec: JobSpec) -> str:
        """Start the job and return its job id. Must not block on the job finishing."""
        ...

    def status(self, job_id: str) -> JobStatus: ...

    def logs(self, job_id: str, *, tail: int | None = None) -> str: ...

    def cancel(self, job_id: str) -> None:
        """Stop the job and release the machine so nothing keeps billing."""
        ...

    def list_jobs(self) -> list[JobStatus]: ...

    def pull(
        self, job_id: str, dest: Path, *, on_progress: ProgressCallback | None = None
    ) -> list[Path]:
        """Download the job's artifacts into `dest` and return the local paths."""
        ...


class GpuOfferLike(Protocol):
    """A rentable GPU type as the `job` commands display it."""

    @property
    def id(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def memory_gb(self) -> int: ...
    @property
    def price(self) -> float | None: ...
    @property
    def availability(self) -> str | None: ...
    @property
    def datacenters(self) -> Mapping[str, str]: ...


class LaunchedLike(Protocol):
    """What a launch reports about the machine it started."""

    @property
    def id(self) -> str: ...
    @property
    def cost(self) -> float | None: ...


class SettingsLike(Protocol):
    """The backend's resolved configuration, as far as the generic job commands need it."""

    @property
    def datacenter(self) -> str: ...

    def volume_ref(self) -> VolumeRef: ...


class LaunchBackend(ComputeBackend, Protocol):
    """A `ComputeBackend` that prices and launches machines (what `job submit` drives)."""

    @property
    def config(self) -> SettingsLike: ...

    def gpu_offers(
        self, *, cloud: str = "SECURE", count: int = 1, availability: bool = True
    ) -> Sequence[GpuOfferLike]: ...

    def launch(self, spec: JobSpec) -> tuple[str, LaunchedLike]:
        """Start the job; return its id and the machine it landed on."""
        ...


@runtime_checkable
class Reaper(Protocol):
    """A backend that can find and delete machines of finished or overdue jobs."""

    def terminate_machine(self, machine_id: str) -> bool: ...

    def reap_plan(self) -> list[ReapItem]: ...


@runtime_checkable
class VolumeInspector(Protocol):
    """A backend that can say what is on its storage volume and how big the volume is.

    Read-only: used to check that a training run fits before anything is uploaded.
    """

    def volume_objects(self) -> Mapping[str, int]:
        """Every file on the volume: object key -> size in bytes."""
        ...

    def volume_capacity_gb(self) -> int | None:
        """The volume's size in GB, or None when the provider does not say."""
        ...
