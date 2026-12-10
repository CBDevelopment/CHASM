"""`chasm job ...` works for training jobs: the job id, status.json and outputs/ layout are the
same as for SAM, so list, status, logs, wait, download, cancel and reap need nothing train-specific.

The real `RunpodBackend` runs here over a fake pod API and a fake volume store (no network)."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from rich.console import Console
from typer.testing import CliRunner

pytest.importorskip("boto3")

from chasm.cli import app
from chasm.commands import job as job_cmd
from chasm.compute import JobSpec, JobState, JobStatus, VolumeRef, remote_train
from chasm.compute.runpod import backend as backend_mod
from chasm.compute.runpod.api import PodInfo, RunpodApi
from chasm.compute.runpod.backend import RunpodBackend
from chasm.compute.runpod.config import RunpodConfig
from chasm.compute.runpod.volume import VolumeStore

runner = CliRunner()
TRAIN = "20261209-0142-train-a1b2c3"
CONFIG = RunpodConfig(volume_id="vol123", datacenter="EU-RO-1")
STARTED = datetime(2026, 12, 9, 1, 43, tzinfo=UTC)


class FakeApi:
    def __init__(self) -> None:
        self.pods: list[PodInfo] = []
        self.created: list[tuple[JobSpec, str, list[str]]] = []
        self.terminated: list[str] = []

    def create_pod(
        self, spec: JobSpec, job_id: str, command: list[str], *, queue: bool = False
    ) -> PodInfo:
        self.created.append((spec, job_id, list(command)))
        return PodInfo(id="pod1", name=job_id, status="PROVISIONING", cost=0.27)

    def find_pod(self, job_id: str) -> PodInfo | None:
        return next((p for p in self.pods if p.name == job_id), None)

    def list_pods(self, name_prefix: str | None = None) -> list[PodInfo]:
        return list(self.pods)

    def terminate_pod(self, pod_id: str) -> bool:
        self.terminated.append(pod_id)
        self.pods = [p for p in self.pods if p.id != pod_id]
        return True


class FakeStore:
    """The volume as the pod leaves it after a training job."""

    def __init__(self) -> None:
        self.statuses: dict[str, JobStatus] = {}
        self.logs: dict[str, str] = {}
        self.files: dict[str, bytes] = {}

    def read_status(self, job_id: str) -> JobStatus | None:
        return self.statuses.get(job_id)

    def list_job_ids(self) -> list[str]:
        return sorted(self.statuses, reverse=True)

    def read_log(self, job_id: str, tail: int | None = None) -> str:
        text = self.logs.get(job_id, "")
        return "\n".join(text.splitlines()[-tail:]) + "\n" if tail else text

    def download_job(
        self, job_id: str, dest: Path, on_progress: Callable[[int], None] | None = None
    ) -> list[Path]:
        out: list[Path] = []
        for name, body in self.files.items():
            target = dest / job_id / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
            out.append(target)
            if on_progress:
                on_progress(len(body))
        return out


def status(state: JobState, **extra: Any) -> JobStatus:
    return JobStatus(TRAIN, state, started_at=STARTED, **extra)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeApi, FakeStore]:
    monkeypatch.setattr(job_cmd, "console", Console(width=300))
    api, store = FakeApi(), FakeStore()
    backend = RunpodBackend(cast(RunpodApi, api), CONFIG, cast(VolumeStore, store))
    monkeypatch.setattr(backend_mod, "make_backend", lambda: backend)
    store.statuses[TRAIN] = status(JobState.SUCCEEDED, exit_code=0)
    store.logs[TRAIN] = "stage 0 8px fixed: 100 epoch(s)\nfinished in 3s\n"
    store.files = {
        "outputs/final_model.pt": b"m" * 50,
        "outputs/run.json": b"{}",
        "status.json": b"{}",
    }
    return api, store


def test_list_status_logs_and_download_work_for_a_training_job(
    world: tuple[FakeApi, FakeStore], tmp_path: Path
) -> None:
    listed = runner.invoke(app, ["job", "list", "--json"])
    assert listed.exit_code == 0
    jobs = json.loads(listed.stdout)["data"]["jobs"]
    assert [j["jobId"] for j in jobs] == [TRAIN] and jobs[0]["state"] == "succeeded"
    one = runner.invoke(app, ["job", "status", TRAIN, "--json"])
    assert one.exit_code == 0 and json.loads(one.stdout)["data"]["state"] == "succeeded"
    logs = runner.invoke(app, ["job", "logs", TRAIN, "--tail", "1"])
    assert logs.exit_code == 0 and "finished in 3s" in logs.stdout
    got = runner.invoke(app, ["job", "download", TRAIN, "-o", str(tmp_path), "--json"])
    assert got.exit_code == 0, got.output
    assert (tmp_path / TRAIN / "outputs" / "final_model.pt").read_bytes() == b"m" * 50


def test_wait_mirrors_a_training_jobs_result(world: tuple[FakeApi, FakeStore]) -> None:
    _api, store = world
    ok = runner.invoke(app, ["job", "wait", TRAIN, "--json"])
    assert ok.exit_code == 0 and json.loads(ok.stdout)["data"]["outcome"] == "finished"
    store.statuses[TRAIN] = status(
        JobState.FAILED, exit_code=124, detail="timed out after 0.5 hours", phase="run"
    )
    late = runner.invoke(app, ["job", "wait", TRAIN, "--json"])
    assert late.exit_code == 1
    assert json.loads(late.stdout)["data"]["failure"]["kind"] == "timeout"


def test_a_finished_training_jobs_pod_is_stopped_by_status_and_reap(
    world: tuple[FakeApi, FakeStore],
) -> None:
    api, _store = world
    api.pods = [PodInfo(id="pod1", name=TRAIN, status="RUNNING", cost=0.27)]
    reap = runner.invoke(app, ["job", "reap", "--dry-run", "--json"])
    assert reap.exit_code == 0
    pods = json.loads(reap.stdout)["data"]["pods"]
    assert [p["jobId"] for p in pods] == [TRAIN] and api.terminated == []
    runner.invoke(app, ["job", "reap", "--json"])
    assert api.terminated == ["pod1"]
    api.pods = [PodInfo(id="pod2", name=TRAIN, status="RUNNING", cost=0.27)]
    runner.invoke(app, ["job", "status", TRAIN])  # the watchdog
    assert api.terminated == ["pod1", "pod2"]


def test_cancel_stops_a_running_training_job(world: tuple[FakeApi, FakeStore]) -> None:
    api, store = world
    store.statuses[TRAIN] = status(JobState.RUNNING)
    api.pods = [PodInfo(id="pod1", name=TRAIN, status="RUNNING", cost=0.27)]
    result = runner.invoke(app, ["job", "cancel", TRAIN, "--yes"])
    assert result.exit_code == 0 and api.terminated == ["pod1"]


def test_the_real_backend_launches_the_job_id_the_plan_chose(
    tmp_path: Path, world: tuple[FakeApi, FakeStore]
) -> None:
    """`JobSpec.job_id` makes the id (and so the run folder in the command) known up front."""
    api, _ = world
    backend = RunpodBackend(cast(RunpodApi, api), CONFIG, None)
    command = (
        "python3",
        "-m",
        "chasm.train.remote",
        "--run-dir",
        f"/workspace/runs/{TRAIN}",
        "--out",
        f"/workspace/jobs/{TRAIN}/outputs",
    )
    spec = remote_train.make_spec(
        VolumeRef("vol123", "EU-RO-1"),
        command,
        ["NVIDIA RTX A5000"],
        requirement="chasm-2026[remote-train] @ file:///workspace/wheels/ab/x.whl",
        max_hours=0.5,
        job_id=TRAIN,
    )
    job_id, pod = backend.launch(spec)
    assert job_id == TRAIN and pod.name == TRAIN
    created_spec, created_id, argv = api.created[0]
    assert created_id == TRAIN and created_spec.command == command  # nothing to expand
    script = argv[-1]
    # the pod script is the same lean bootstrap SAM uses: EXIT trap, timeout, restart guard
    assert "trap terminate_pod EXIT" in script and "timeout -k 30 1800" in script
    assert "job already finished" in script and f"/workspace/jobs/{TRAIN}" in script
    assert "pip install --no-cache-dir numpy astropy" in script
    other = backend.launch(
        JobSpec(name="train", command=("x",), gpu_types=("g",), volume=VolumeRef("v", "d"))
    )
    assert other[0] != TRAIN and "-train-" in other[0]
