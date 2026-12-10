"""What every remote chasm job shares: the wheel, the volume layout and the lean job spec.

Domain layer (no typer/rich). `remote_sam` and `remote_train` build on it; nothing here knows what
the job computes. It needs only something that can copy files to the network volume (`Uploader`),
so tests use a fake.

Volume layout (paths are relative to the volume root, mounted at `/workspace` on a pod):

    data/drawings/<YYYY>/...            SAM: the drawings of one year
    data/aia/..., data/chasm_swpc_*     training: only the files a run needs (see remote_train)
    data_extra/aia/...                  training: converted overlay maps (`--extra-aia-dir`)
    wheels/<sha8>/<file>.whl            chasm itself, built from the local checkout (`ship_wheel`)
    checkpoints/                        SAM checkpoint, downloaded once by the pod and reused
    runs/<job id>/                      training checkpoints (not in the job folder: `job download`
                                        would otherwise fetch them)
    jobs/<job id>/outputs/              what the job hands back (see `chasm.compute.jobs`)
"""

import hashlib
import importlib.util
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from chasm.compute.base import ComputeError, ProgressCallback
from chasm.compute.spec import DEFAULT_MOUNT, JobSpec, VolumeRef

DATA_PREFIX = "data"
EXTRA_DATA_PREFIX = "data_extra"
WHEELS_PREFIX = "wheels"
CHECKPOINTS_DIR = "checkpoints"
RUNS_PREFIX = "runs"
PYTHON_VERSION = "3.13"  # only for the fallback venv, when the image has no usable torch
PROJECT_NAME = "chasm-2026"


@runtime_checkable
class Uploader(Protocol):
    """The slice of the backend this module needs (`RunpodBackend` satisfies it)."""

    def upload_file(
        self,
        local: Path,
        key: str,
        *,
        force: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> str: ...

    def upload_dir(
        self,
        local_dir: Path,
        prefix: str,
        *,
        include: Callable[[Path], bool] | None = None,
        force: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> Any: ...

    def object_exists(self, key: str) -> bool: ...


# ---- the wheel --------------------------------------------------------------------------


@dataclass(frozen=True)
class Wheel:
    path: Path
    sha8: str  # first 8 hex digits of the wheel's sha256: the volume folder name
    size: int
    key: str  # object key on the volume, wheels/<sha8>/<file>
    requirement: str  # what the pod `pip install`s


def find_project_root(start: Path | None = None) -> Path:
    """The chasm source checkout (the folder whose pyproject.toml names `chasm-2026`).

    Looks upward from `start` (default: the current folder), then from this installed module,
    so it works from a sub-folder of the repo and when run from elsewhere with an editable
    install. An installed (non-editable) chasm has no source to build a wheel from.
    """
    for origin in (start or Path.cwd(), Path(__file__).resolve().parent):
        for folder in (origin.resolve(), *origin.resolve().parents):
            pyproject = folder / "pyproject.toml"
            try:
                text = pyproject.read_text(encoding="utf-8")
            except OSError:
                continue
            if f'name = "{PROJECT_NAME}"' in text:
                return folder
    raise ComputeError(
        f"Could not find the chasm source checkout (a pyproject.toml naming {PROJECT_NAME}). "
        "Run this from inside the repository, or pass --project PATH."
    )


Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]


def _run(argv: Sequence[str]) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(list(argv), capture_output=True, text=True, check=False)


def _has_build() -> bool:
    """Whether `python -m build` is available (the fallback when uv is not installed)."""
    return importlib.util.find_spec("build") is not None


def _build_command(project: Path, out_dir: Path) -> list[str]:
    if uv := shutil.which("uv"):
        return [uv, "build", "--wheel", "--out-dir", str(out_dir), str(project)]
    if not _has_build():
        raise ComputeError(
            "Building the wheel needs uv (https://docs.astral.sh/uv/) or the `build` package; "
            "neither was found."
        )
    return [sys.executable, "-m", "build", "--wheel", "--outdir", str(out_dir), str(project)]


def build_wheel(project: Path, out_dir: Path, *, runner: Runner = _run) -> Path:
    """Build chasm's wheel from `project` into `out_dir` and return its path.

    Uses `uv build --wheel` (falls back to `python -m build` only when uv is missing). The
    build is reproducible: unchanged sources give a byte-identical wheel, hence the same sha8,
    which is what lets `ship_wheel` skip re-uploading.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    result = runner(_build_command(project, out_dir))
    if result.returncode != 0:
        tail = "\n".join((result.stderr or result.stdout or "").strip().splitlines()[-8:])
        raise ComputeError(f"Building the wheel failed (exit {result.returncode}):\n{tail}")
    wheels = sorted(out_dir.glob("*.whl"))
    if len(wheels) != 1:
        raise ComputeError(f"Expected one wheel in {out_dir}, found {len(wheels)}")
    return wheels[0]


def describe_wheel(path: Path, *, mount: str = DEFAULT_MOUNT, extras: str) -> Wheel:
    """Hash `path` and work out where it goes on the volume and how the pod installs it.

    `extras` names the lean extra in pyproject.toml of the job (`remote-sam`, `remote-train`).
    """
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    sha8 = digest.hexdigest()[:8]
    key = f"{WHEELS_PREFIX}/{sha8}/{path.name}"
    # PEP 508 direct reference: pip and uv both accept `name[extra] @ file:///abs/path.whl`.
    requirement = f"{PROJECT_NAME}[{extras}] @ file://{mount.rstrip('/')}/{key}"
    return Wheel(path, sha8, path.stat().st_size, key, requirement)


def ship_wheel(
    uploader: Uploader, wheel: Wheel, *, on_progress: ProgressCallback | None = None
) -> str:
    """Put the wheel on the volume unless it is already there: "uploaded" or "skipped".

    The folder name is the wheel's own hash, so an existing object *is* this wheel; presence
    alone is enough and no size comparison is needed.
    """
    if uploader.object_exists(wheel.key):
        return "skipped"
    return uploader.upload_file(wheel.path, wheel.key, force=True, on_progress=on_progress)


# ---- the pod command and job spec -------------------------------------------------------


def mount_root(mount: str = DEFAULT_MOUNT) -> str:
    return mount.rstrip("/")


def pod_argv(module: str, args: Sequence[str]) -> tuple[str, ...]:
    """`python3 -m <module> <args>`: how every lean job starts on the pod."""
    return ("python3", "-m", module, *args)


def lean_spec(
    name: str,
    volume: VolumeRef,
    command: Sequence[str],
    gpus: Sequence[str],
    *,
    requirement: str,
    requirements: Sequence[str],
    max_hours: float | None,
    container_disk_gb: int = 50,
    job_id: str | None = None,
) -> JobSpec:
    """A JobSpec for a lean job: the shipped wheel (no deps) plus the listed packages, on the
    image's own torch; the Python 3.13 venv is only the fallback. Cleans the old volume cache."""
    return JobSpec(
        name=name,
        command=tuple(command),
        gpu_types=tuple(gpus),
        volume=volume,
        container_disk_gb=container_disk_gb,
        install=requirement,
        python_version=PYTHON_VERSION,
        requirements=tuple(requirements),
        clean_volume_cache=True,
        max_hours=max_hours,
        job_id=job_id,
    )
