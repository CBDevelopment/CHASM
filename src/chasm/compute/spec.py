"""Backend-neutral description of a remote GPU job.

A job is just an argv to run on a remote machine plus the resources it needs. The compute
layer never knows what the command *does*: `chasm sam process-swpc`, a training run and a
batch of inference are all the same shape, so new workloads need no changes here.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

DEFAULT_MOUNT = "/workspace"


@dataclass(frozen=True)
class VolumeRef:
    """A persistent volume that holds inputs and artifacts and outlives any machine."""

    id: str
    datacenter: str
    mount_path: str = DEFAULT_MOUNT


@dataclass(frozen=True)
class JobSpec:
    name: str  # short label, becomes part of the job id (e.g. "sam", "train-unet")
    command: tuple[str, ...]  # argv executed on the remote machine; paths live on the volume
    gpu_types: tuple[str, ...]  # acceptable GPU type ids, in order of preference
    volume: VolumeRef
    gpu_count: int = 1
    image: str | None = None  # None -> backend default
    container_disk_gb: int = 50
    cloud: Literal["SECURE", "COMMUNITY"] = "SECURE"
    install: str | None = None  # pip requirement installed before running, e.g. chasm from git
    # Install into a uv-managed venv of this Python (e.g. "3.13") and run the command in it. For
    # images whose system Python is older than the package needs; None -> plain `pip install`.
    python_version: str | None = None
    # Lean install: `install` is then a single package installed with --no-deps, and these are
    # the only third-party packages added. If the image's Python can already import torch and
    # torchvision it is used as is (no venv, no torch download); otherwise a `python_version`
    # venv (default 3.13) gets them plus torch. Empty -> the plain `install` behaviour above.
    requirements: tuple[str, ...] = ()
    # Remove the old `<mount>/.cache` once (marker `<mount>/.cache-cleaned`): earlier installs
    # wrote their package caches onto the volume, which bills per GB-month.
    clean_volume_cache: bool = False
    env: Mapping[str, str] = field(default_factory=dict)
    max_hours: float | None = None  # opt-in hard limit enforced *on the remote machine*
    # Fixed job id (the caller drew it, e.g. so a dry run can show it and the pod command can name
    # the run folder). None -> the backend draws one from `name`.
    job_id: str | None = None

    def __post_init__(self) -> None:
        if not self.command:
            raise ValueError("command must not be empty")
        if not self.gpu_types:
            raise ValueError("at least one GPU type is required")
        if self.gpu_count < 1:
            raise ValueError("gpu_count must be >= 1")
        if self.requirements and not self.install:
            raise ValueError("requirements need an install requirement (the package itself)")
        if self.python_version is not None and not re.fullmatch(r"\d+\.\d+", self.python_version):
            raise ValueError("python_version must look like '3.13'")
        if self.max_hours is not None and self.max_hours <= 0:
            raise ValueError("max_hours must be positive")
        if self.job_id is not None and not re.fullmatch(r"\d{8}-\d{4}-[a-z0-9-]+", self.job_id):
            raise ValueError("job_id must look like 20261209-0142-train-a1b2c3")
