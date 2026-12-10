"""Remote GPU compute. `base` and `spec` are backend-neutral; backends live in subpackages."""

from chasm.compute.base import (
    ComputeBackend,
    ComputeError,
    JobState,
    JobStatus,
    ProgressCallback,
)
from chasm.compute.spec import DEFAULT_MOUNT, JobSpec, VolumeRef

__all__ = [
    "DEFAULT_MOUNT",
    "ComputeBackend",
    "ComputeError",
    "JobSpec",
    "JobState",
    "JobStatus",
    "ProgressCallback",
    "VolumeRef",
]
