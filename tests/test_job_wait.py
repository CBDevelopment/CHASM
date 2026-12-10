"""`job wait` and `job submit --wait`."""

import json
from typing import Any

import pytest
from typer.testing import CliRunner

from chasm.cli import app
from chasm.commands import job as job_cmd
from chasm.compute import ComputeError, JobSpec, JobState, JobStatus
from chasm.compute.runpod.api import PodInfo
from chasm.compute.runpod.config import RunpodConfig

runner = CliRunner()
JOB = "job-1"


class Fake:
    name = "runpod"

    def __init__(self, script: list[Any]) -> None:
        self.config = RunpodConfig(volume_id="vol123", datacenter="EU-RO-1")
        self.script = list(script)  # JobState, JobStatus or Exception, consumed per poll
        self.polls = 0

    def gpu_offers(self, **_: Any) -> list[Any]:
        return []

    def launch(self, spec: JobSpec, *, queue: bool = False) -> tuple[str, PodInfo]:
        return JOB, PodInfo(id="pod1", name=JOB, status="RUNNING", cost=0.5)

    def status(self, job_id: str) -> JobStatus:
        self.polls += 1
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, JobStatus):
            return item
        return JobStatus(job_id, item, exit_code=0 if item is JobState.SUCCEEDED else None)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [0.0]
    sleeps: list[float] = []
    monkeypatch.setattr(job_cmd, "_monotonic", lambda: now[0])

    def fake_sleep(n: float) -> None:
        sleeps.append(n)
        now[0] += n

    monkeypatch.setattr(job_cmd, "_sleep", fake_sleep)
    return sleeps


def use(monkeypatch: pytest.MonkeyPatch, *script: Any) -> Fake:
    fake = Fake(list(script))
    monkeypatch.setattr(job_cmd, "get_backend", lambda provider=None: fake)
    return fake


S = JobState


def test_wait_succeeds_and_prints_state_changes(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    use(monkeypatch, S.PENDING, S.PENDING, S.RUNNING, S.SUCCEEDED)
    result = runner.invoke(app, ["job", "wait", JOB])
    assert result.exit_code == 0, result.output
    for word in ("pending", "running", "succeeded"):
        assert word in result.stdout
    assert result.stdout.count("pending") == 1  # only changes are printed
    assert clock == [20.0, 20.0, 20.0]
    assert f"chasm job download {JOB}" in result.stdout


@pytest.mark.parametrize("state", [S.FAILED, S.CANCELLED])
def test_wait_exit_1_for_failed_or_cancelled(
    monkeypatch: pytest.MonkeyPatch, clock: list[float], state: JobState
) -> None:
    use(monkeypatch, S.RUNNING, state)
    assert runner.invoke(app, ["job", "wait", JOB]).exit_code == 1


def test_wait_unknown_job_exits_2_without_polling_on(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    fake = use(monkeypatch, JobStatus(JOB, S.UNKNOWN, detail="no such job"))
    result = runner.invoke(app, ["job", "wait", JOB])
    assert result.exit_code == 2
    assert "no such job" in result.stderr
    assert fake.polls == 1 and clock == []


def test_wait_timeout_says_job_is_still_billing(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    use(monkeypatch, S.RUNNING)
    result = runner.invoke(app, ["job", "wait", JOB, "--timeout", "0.01", "--poll-interval", "10"])
    assert result.exit_code == 1
    assert "still running" in result.stderr and "billing" in result.stderr
    assert sum(clock) <= 36  # never sleeps past the deadline


def test_wait_tolerates_transient_errors(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    use(monkeypatch, ComputeError("blip"), ComputeError("blip"), S.SUCCEEDED)
    assert runner.invoke(app, ["job", "wait", JOB]).exit_code == 0


def test_wait_gives_up_after_repeated_errors_and_says_state_unknown(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    fake = use(monkeypatch, ComputeError("down"))
    result = runner.invoke(app, ["job", "wait", JOB])
    assert result.exit_code == 1
    assert "unknown" in result.stderr and "may still be running" in result.stderr
    assert fake.polls == 3


def test_poll_interval_has_a_floor() -> None:
    assert runner.invoke(app, ["job", "wait", JOB, "--poll-interval", "0"]).exit_code == 2


def test_wait_json_is_one_document_with_progress_on_stderr(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    use(monkeypatch, S.RUNNING, S.SUCCEEDED)
    result = runner.invoke(app, ["job", "wait", JOB, "--json"])
    assert result.exit_code == 0
    doc = json.loads(result.stdout)
    assert doc["command"] == "job wait"
    assert doc["data"]["state"] == "succeeded" and doc["data"]["timedOut"] is False
    assert "running" in result.stderr


def test_wait_json_timeout_is_data_and_exit_1(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    use(monkeypatch, S.RUNNING)
    result = runner.invoke(app, ["job", "wait", JOB, "--json", "--timeout", "0.01"])
    assert result.exit_code == 1
    assert json.loads(result.stdout)["data"]["timedOut"] is True


SUBMIT = ["job", "submit", "-g", "NVIDIA A40", "--no-install", "--yes", "--wait"]


def test_submit_wait_returns_the_jobs_exit_code(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    use(monkeypatch, S.RUNNING, S.SUCCEEDED)
    result = runner.invoke(app, [*SUBMIT, "--", "python", "-c", "1"])
    assert result.exit_code == 0, result.output
    assert "Launched" in result.stdout and "succeeded" in result.stdout


def test_submit_wait_failed_job_exits_1(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    use(monkeypatch, S.FAILED)
    assert runner.invoke(app, [*SUBMIT, "--", "python", "-c", "1"]).exit_code == 1


def test_submit_wait_tolerates_a_brief_unknown_after_launch(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    use(monkeypatch, S.UNKNOWN, S.UNKNOWN, S.RUNNING, S.SUCCEEDED)
    assert runner.invoke(app, [*SUBMIT, "--", "python", "-c", "1"]).exit_code == 0


def test_submit_wait_json_has_launch_and_wait_in_one_document(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    use(monkeypatch, S.SUCCEEDED)
    result = runner.invoke(app, [*SUBMIT, "--json", "--", "python", "-c", "1"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["data"]
    assert data["launched"] is True and data["jobId"] == JOB
    assert data["wait"]["state"] == "succeeded"


def test_submit_without_wait_has_null_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, S.RUNNING)
    args = [a for a in SUBMIT if a != "--wait"]
    result = runner.invoke(app, [*args, "--json", "--", "python", "-c", "1"])
    assert json.loads(result.stdout)["data"]["wait"] is None
