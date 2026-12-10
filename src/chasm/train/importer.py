"""Bring a remote training run home: validate the job's outputs, then install them atomically.

The pod hands back (see `chasm.train.remote`): `final_model.pt`, `run.json`, `history.json` and
`done.json` (a manifest with the model's size and sha256). Nothing is trusted until it has been
checked here: the manifest names this job, the model has the recorded size and hash, it loads
through `chasm.train.compat.load_checkpoint` (tensors and plain values only, never an arbitrary
pickle), its parameters equal the ones in `run.json`, its parameter count matches, and the run
says it completed every stage. Only then are files written, each through a `.part` file; the model
is moved into place last, so a folder that has `final_model.pt` is complete.

Domain layer: imports torch (through `compat`) but never typer or rich; raises `TrainImportError`.
"""

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chasm.train.params import TrainParams

FINAL_FILE = "final_model.pt"
RUN_FILE = "run.json"
HISTORY_FILE = "history.json"
DONE_FILE = "done.json"
REMOTE_FORMAT = "chasm-train-remote"
RUN_FORMAT = "chasm-train-run"
# Installed in this order: the model last, so its presence means the import finished.
INSTALL_ORDER = (DONE_FILE, HISTORY_FILE, RUN_FILE, FINAL_FILE)


class TrainImportError(Exception):
    """The job's outputs are missing, corrupt or do not belong together."""


@dataclass(frozen=True)
class RemoteRun:
    job_id: str
    dataset: str
    folder: Path  # where the validated files are (the downloaded outputs/)
    sha256: str
    size: int
    parameters: int
    max_resolution: int
    stages: int
    days: int
    seed: int | None
    seed_fixed: bool | None
    seconds: float | None


@dataclass
class InstallReport:
    dest: Path
    written: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    replaced: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.conflicts


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TrainImportError(
            f"{path.name} is missing or not valid JSON ({type(exc).__name__})"
        ) from exc
    if not isinstance(data, dict):
        raise TrainImportError(f"{path.name} is not a JSON object")
    return data


def validate(folder: Path, job_id: str) -> RemoteRun:
    """Check the downloaded outputs of `job_id`. Raises `TrainImportError` naming the problem."""
    for name in INSTALL_ORDER:
        if not (folder / name).is_file():
            raise TrainImportError(
                f"{name} is not in the job's outputs: the job did not finish training "
                "(see `chasm job logs`)"
            )
    done = _read_json(folder / DONE_FILE)
    run = _read_json(folder / RUN_FILE)
    if done.get("format") != REMOTE_FORMAT:
        raise TrainImportError(f"{DONE_FILE} is not a {REMOTE_FORMAT} manifest")
    if done.get("jobId") != job_id:
        raise TrainImportError(
            f"{DONE_FILE} belongs to job {done.get('jobId')!r}, not {job_id!r}: wrong job's files"
        )
    final = folder / FINAL_FILE
    manifest = done.get("finalModel")
    if not isinstance(manifest, dict) or manifest.get("file") != FINAL_FILE:
        raise TrainImportError(f"{DONE_FILE} does not describe {FINAL_FILE}")
    size = final.stat().st_size
    if size != manifest.get("bytes"):
        raise TrainImportError(
            f"{FINAL_FILE} is {size} bytes but the job wrote {manifest.get('bytes')}: "
            "the download is incomplete or the file was damaged"
        )
    digest = sha256_file(final)
    if digest != manifest.get("sha256"):
        raise TrainImportError(f"{FINAL_FILE} does not match the job's recorded sha256")

    if run.get("format") != RUN_FORMAT or run.get("status") != "completed":
        raise TrainImportError(f"{RUN_FILE} does not describe a completed training run")
    try:
        params = TrainParams.from_json(json.dumps(run["params"]))
        history = json.loads((folder / HISTORY_FILE).read_text(encoding="utf-8"))
    except (KeyError, TypeError, ValueError) as exc:
        raise TrainImportError(f"{RUN_FILE} or {HISTORY_FILE} is malformed ({exc})") from exc
    n_stages = len(params.stages())
    if run.get("completedStages") != n_stages or len(history) != n_stages:
        raise TrainImportError(
            f"the run recorded {run.get('completedStages')} of {n_stages} stages "
            f"(history has {len(history) if isinstance(history, list) else '?'})"
        )

    from chasm.train import compat  # torch is needed only here, so the CLI starts without it

    try:
        checkpoint = compat.load_checkpoint(final, map_location="cpu")
    except compat.ModelFileError as exc:
        raise TrainImportError(f"{FINAL_FILE} does not load: {exc}") from exc
    if checkpoint.params != params:
        raise TrainImportError(
            f"{FINAL_FILE} was trained with different parameters than {RUN_FILE}"
        )
    if checkpoint.step != len(params.dims) - 1 or checkpoint.fade:
        raise TrainImportError(f"{FINAL_FILE} is not the finished model (stage {checkpoint.step})")
    count = sum(p.numel() for p in checkpoint.model.parameters())
    expected = {run.get("modelParameters"), done.get("modelParameters")}
    if expected != {count}:
        raise TrainImportError(
            f"{FINAL_FILE} has {count} parameters but the run recorded {sorted(map(str, expected))}"
        )
    days = run.get("days", {}).get("used", [])
    return RemoteRun(
        job_id=job_id,
        dataset=str(done.get("dataset", "")),
        folder=folder,
        sha256=digest,
        size=size,
        parameters=count,
        max_resolution=params.max_resolution,
        stages=n_stages,
        days=len(days),
        seed=run.get("seed"),
        seed_fixed=run.get("seedFixed"),
        seconds=done.get("seconds"),
    )


def install(run: RemoteRun, dest: Path, *, force: bool = False) -> InstallReport:
    """Write the validated files into `dest` atomically; differing files need `force`.

    Identical files are left alone. Nothing is written when any file would be a conflict, so a
    folder is never half old and half new. Each file goes through `<name>.part`.
    """
    report = InstallReport(dest)
    todo: list[tuple[str, bool]] = []
    for name in INSTALL_ORDER:
        target = dest / name
        if not target.exists():
            todo.append((name, False))
        elif sha256_file(target) == sha256_file(run.folder / name):
            report.unchanged.append(name)
        elif force:
            todo.append((name, True))
        else:
            report.conflicts.append(name)
    if report.conflicts or not todo:
        return report
    dest.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[str, Path, bool]] = []
    try:
        for name, replacing in todo:
            part = dest / (name + ".part")
            shutil.copyfile(run.folder / name, part)
            staged.append((name, part, replacing))
        for name, part, replacing in staged:
            part.replace(dest / name)
            (report.replaced if replacing else report.written).append(name)
    finally:
        for _name, part, _replacing in staged:
            part.unlink(missing_ok=True)
    return report
