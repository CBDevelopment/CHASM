"""Run SAM on one year of drawings on a remote GPU: what to upload, which wheel, what the pod runs.

Domain layer (no typer/rich): the commands call these, show the plan and decide whether to
spend. Nothing here talks to the Runpod pod API; it only needs something that can copy files to
the network volume (`Uploader`), so tests use a fake.

Volume layout this module owns:

    data/drawings/<YYYY>/...        the drawings of one year (uploaded, skipped when unchanged)
    wheels/<sha8>/<file>.whl        chasm itself, built from the local checkout (`ship_wheel`)
    checkpoints/                    the SAM checkpoint the pod downloads once and reuses
    jobs/<job id>/outputs/<YYYY>/   the masks (written by the job; see `chasm.compute.jobs`)
"""

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chasm.compute import remote_common
from chasm.compute.base import ComputeError, ProgressCallback
from chasm.compute.remote_common import (
    CHECKPOINTS_DIR,
    PROJECT_NAME,
    PYTHON_VERSION,
    WHEELS_PREFIX,
    Runner,
    Uploader,
    Wheel,
    build_wheel,
    find_project_root,
    ship_wheel,
)
from chasm.compute.spec import DEFAULT_MOUNT, JobSpec, VolumeRef
from chasm.data import names
from chasm.sam.checkpoints import SamError
from chasm.sam.params import MaskParams
from chasm.sam.years import parse_year, year_dir

DRAWINGS_PREFIX = "data/drawings"
MODEL_TYPES = ("vit_h", "vit_l", "vit_b")
DEFAULT_MODEL = "vit_h"
EXTRAS = "remote-sam"  # the lean extra in pyproject.toml; torch comes from the pod image
# Installed on the pod next to the chasm wheel (which goes in with --no-deps). Unpinned on
# purpose: the image's own numpy/pillow stay if they already work (torch is built against them).
# tests/test_remote_entry.py checks this list against the `remote-sam` extra.
LEAN_REQUIREMENTS = ("numpy", "pillow", "opencv-python-headless", "segment-anything")
REMOTE_MODULE = "chasm.sam.remote"

__all__ = [
    "CHECKPOINTS_DIR",
    "DEFAULT_MODEL",
    "DRAWINGS_PREFIX",
    "EXTRAS",
    "LEAN_REQUIREMENTS",
    "MODEL_TYPES",
    "PROJECT_NAME",
    "PYTHON_VERSION",
    "REMOTE_MODULE",
    "WHEELS_PREFIX",
    "Runner",
    "UploadPlan",
    "Uploader",
    "Wheel",
    "build_wheel",
    "describe_wheel",
    "find_project_root",
    "make_spec",
    "mask_flags",
    "plan_drawings_upload",
    "pod_command",
    "ship_wheel",
    "upload_drawings",
]


def describe_wheel(path: Path, *, mount: str = DEFAULT_MOUNT) -> Wheel:
    """Hash `path`; the pod installs it with the `remote-sam` extra."""
    return remote_common.describe_wheel(path, mount=mount, extras=EXTRAS)


# ---- the drawings -----------------------------------------------------------------------


@dataclass(frozen=True)
class UploadPlan:
    source: Path  # INPUT_DIR/YYYY
    prefix: str  # data/drawings/YYYY
    files: int
    total_bytes: int


def plan_drawings_upload(input_dir: Path, year: str) -> UploadPlan:
    """What uploading one year of drawings involves (local scan only; touches no network)."""
    try:
        source = year_dir(input_dir, year)
    except SamError as exc:
        raise ComputeError(str(exc)) from exc
    images = names.find_images(source)
    if not images:
        raise ComputeError(f"No drawing images found in {source}")
    return UploadPlan(
        source=source,
        prefix=f"{DRAWINGS_PREFIX}/{year}",
        files=len(images),
        total_bytes=sum(p.stat().st_size for p in images),
    )


def upload_drawings(
    uploader: Uploader, plan: UploadPlan, *, on_progress: ProgressCallback | None = None
) -> Any:
    """Copy the planned year to the volume; files already there with the same size are skipped."""
    return uploader.upload_dir(
        plan.source, plan.prefix, include=names.is_image, on_progress=on_progress
    )


# ---- what the pod runs ------------------------------------------------------------------


def mask_flags(params: MaskParams) -> tuple[str, ...]:
    """`process-swpc` flags for the mask settings that differ from the defaults."""
    defaults = MaskParams()
    flags: list[str] = []
    for field in dataclasses.fields(MaskParams):
        value = getattr(params, field.name)
        if value != getattr(defaults, field.name):
            flags += [f"--{field.name.replace('_', '-')}", str(value)]
    return tuple(flags)


def pod_command(
    year: str,
    *,
    model_type: str = DEFAULT_MODEL,
    limit: int | None = None,
    params: MaskParams | None = None,
    mount: str = DEFAULT_MOUNT,
) -> tuple[str, ...]:
    """The job's argv: the lean entry point, which fetches the checkpoint (once) and runs SAM.

    `{output}` is expanded by the backend to the job's output folder on the volume, so the masks
    land in `outputs/<year>/` and `chasm sam import` can pull them back.
    """
    try:
        parse_year(year)
    except SamError as exc:
        raise ComputeError(str(exc)) from exc
    if model_type not in MODEL_TYPES:
        raise ComputeError(f"model type must be one of {', '.join(MODEL_TYPES)}, not {model_type}")
    root = mount.rstrip("/")
    argv = [
        "python3",
        "-m",
        REMOTE_MODULE,
        "--drawings",
        f"{root}/{DRAWINGS_PREFIX}",
        "--year",
        year,
        "--out",
        "{output}",
        "--checkpoint-dir",
        f"{root}/{CHECKPOINTS_DIR}",
        "--model-type",
        model_type,
    ]
    if limit is not None:
        argv += ["--limit", str(limit)]
    argv += list(mask_flags(params or MaskParams()))
    return tuple(argv)


def make_spec(
    volume: VolumeRef,
    command: Sequence[str],
    gpus: Sequence[str],
    *,
    requirement: str,
    max_hours: float | None,
    container_disk_gb: int = 50,
) -> JobSpec:
    """A JobSpec for the SAM job: the shipped wheel (no deps) plus the lean packages, on the
    image's own torch; the Python 3.13 venv is only the fallback. Cleans the old volume cache."""
    return remote_common.lean_spec(
        "sam",
        volume,
        command,
        gpus,
        requirement=requirement,
        requirements=LEAN_REQUIREMENTS,
        max_hours=max_hours,
        container_disk_gb=container_disk_gb,
    )
