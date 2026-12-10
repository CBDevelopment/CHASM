"""A finished job must never leave a pod billing: the watchdog, `job reap`, failure reports."""

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from typer.testing import CliRunner

pytest.importorskip("boto3")

from chasm.cli import app
from chasm.commands import job as job_cmd
from chasm.compute import ComputeError, JobState, JobStatus
from chasm.compute.base import ReapItem
from chasm.compute.runpod.api import PodInfo
from chasm.compute.runpod.backend import RunpodBackend, overdue
from tests.test_compute_backend import JOB, OTHER, FakeApi, FakeStore, make_backend, pod, vol_status
from tests.test_job_cli import FakeBackend, wide_console  # noqa: F401

runner = CliRunner()
NOW = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)


# ---- backend: what is left over, what is genuinely running -------------------------------


def _backend(pods: list[PodInfo], statuses: dict[str, JobStatus]) -> tuple[RunpodBackend, FakeApi]:
    store = FakeStore()
    store.statuses.update(statuses)
    api = FakeApi()
    api.pods = pods
    backend, _, _ = make_backend(api, store)
    return backend, api


def test_reap_plan_flags_a_running_pod_whose_job_finished() -> None:
    backend, _ = _backend(
        [pod(JOB, "RUNNING")], {JOB: vol_status(JobState.FAILED, exit_code=2, max_hours=1)}
    )
    [item] = backend.reap_plan(NOW)
    assert (item.job_id, item.machine_id) == (JOB, "pod1")
    assert "failed" in item.reason and "RUNNING" in item.reason


def test_reap_plan_leaves_a_genuinely_running_job_alone() -> None:
    started = datetime(2026, 12, 9, 11, 30, tzinfo=UTC)
    running = JobStatus(JOB, JobState.RUNNING, started_at=started, max_hours=1.0)
    backend, _ = _backend([pod(JOB, "RUNNING")], {JOB: running})
    assert backend.reap_plan(NOW) == []


def test_reap_plan_flags_a_job_far_past_its_limit() -> None:
    started = NOW - timedelta(hours=1, minutes=30)
    running = JobStatus(JOB, JobState.RUNNING, started_at=started, max_hours=1.0)
    backend, _ = _backend([pod(JOB, "RUNNING")], {JOB: running})
    [item] = backend.reap_plan(NOW)
    assert "past its 1 h limit" in item.reason


def test_reap_plan_ignores_pods_that_are_not_chasm_jobs_and_unreadable_jobs() -> None:
    other = PodInfo(id="x", name="my-notebook", status="RUNNING", cost=1.0)
    nostatus = PodInfo(id="y", name=OTHER, status="RUNNING", cost=1.0)
    backend, _ = _backend([other, nostatus], {})
    assert backend.reap_plan(NOW) == []


def test_reap_plan_flags_exited_pods_too() -> None:
    backend, _ = _backend([pod(JOB, "EXITED")], {})
    [item] = backend.reap_plan(NOW)
    assert item.reason == "pod is EXITED"


def test_overdue_needs_a_limit_a_start_and_a_running_job() -> None:
    old = NOW - timedelta(hours=5)
    assert overdue(JobStatus(JOB, JobState.RUNNING, started_at=old, max_hours=1), NOW)
    assert not overdue(JobStatus(JOB, JobState.RUNNING, started_at=old), NOW)
    assert not overdue(JobStatus(JOB, JobState.FAILED, started_at=old, max_hours=1), NOW)


def test_status_of_an_overdue_job_says_how_to_stop_it() -> None:
    started = datetime.now(UTC) - timedelta(hours=3)
    running = JobStatus(JOB, JobState.RUNNING, started_at=started, max_hours=1.0)
    backend, _ = _backend([pod(JOB, "RUNNING")], {JOB: running})
    assert "chasm job reap" in (backend.status(JOB).detail or "")
    assert "chasm job reap" in (backend.list_jobs()[0].detail or "")


def test_terminate_machine_deletes_the_pod() -> None:
    backend, api = _backend([], {})
    assert backend.terminate_machine("pod9") is True and api.terminated == ["pod9"]


# ---- CLI: watchdog + reap ----------------------------------------------------------------


class ReapFake(FakeBackend):
    def __init__(self) -> None:
        super().__init__()
        self.plan: list[ReapItem] = []
        self.terminated: list[str] = []
        self.terminate_error: ComputeError | None = None

    def terminate_machine(self, machine_id: str) -> bool:
        if self.terminate_error:
            raise self.terminate_error
        self.terminated.append(machine_id)
        return True

    def reap_plan(self) -> list[ReapItem]:
        return list(self.plan)


@pytest.fixture
def reap_fake(monkeypatch: pytest.MonkeyPatch) -> ReapFake:
    fake = ReapFake()
    monkeypatch.setattr(job_cmd, "get_backend", lambda provider=None: fake)
    return fake


def finished(state: JobState = JobState.FAILED, **kw: Any) -> JobStatus:
    return JobStatus(JOB, state, exit_code=2, machine_id="pod1", hourly_cost=0.24, **kw)


@pytest.mark.parametrize("cmd", [["status", JOB], ["wait", JOB], ["list"], ["logs", JOB]])
def test_every_read_command_stops_a_finished_jobs_pod(reap_fake: ReapFake, cmd: list[str]) -> None:
    reap_fake.statuses[JOB] = finished()
    reap_fake.jobs = [finished()]
    runner.invoke(app, ["job", *cmd])
    assert reap_fake.terminated == ["pod1"]


def test_watchdog_says_so_and_is_audited(reap_fake: ReapFake, chasm_home: Any) -> None:
    reap_fake.statuses[JOB] = finished(JobState.SUCCEEDED)
    result = runner.invoke(app, ["job", "status", JOB])
    assert "still running after the job finished: terminated" in result.output
    audit = "".join(p.read_text() for p in chasm_home.rglob("*.jsonl"))
    assert "job watchdog" in audit and "pod1" in audit


def test_watchdog_leaves_a_running_job_alone(reap_fake: ReapFake) -> None:
    reap_fake.statuses[JOB] = JobStatus(JOB, JobState.RUNNING, machine_id="pod1", hourly_cost=0.2)
    runner.invoke(app, ["job", "status", JOB])
    assert reap_fake.terminated == []


def test_watchdog_failure_is_reported_with_the_manual_fix(reap_fake: ReapFake) -> None:
    reap_fake.statuses[JOB] = finished()
    reap_fake.terminate_error = ComputeError("api down")
    result = runner.invoke(app, ["job", "status", JOB])
    assert result.exit_code == 1  # the job failed; the watchdog never changes the verdict
    assert "could not be stopped" in result.output and "chasm job reap" in result.output


def test_reap_dry_run_lists_and_stops_nothing(reap_fake: ReapFake) -> None:
    reap_fake.plan = [ReapItem(JOB, "pod1", "RUNNING", "job failed but its pod is still RUNNING")]
    result = runner.invoke(app, ["job", "reap", "--dry-run"])
    assert result.exit_code == 0 and "Would stop pod pod1" in result.output
    assert reap_fake.terminated == []


def test_reap_stops_the_pods_and_json_says_which(reap_fake: ReapFake) -> None:
    reap_fake.plan = [ReapItem(JOB, "pod1", "RUNNING", "why", 0.24)]
    result = runner.invoke(app, ["job", "reap", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.stdout)["data"]
    assert (
        data["stopped"] == ["pod1"] and data["errors"] == [] and data["pods"][0]["podId"] == "pod1"
    )
    assert reap_fake.terminated == ["pod1"]


def test_reap_nothing_to_do_and_a_failing_termination(reap_fake: ReapFake) -> None:
    assert "Nothing to stop" in runner.invoke(app, ["job", "reap"]).output
    reap_fake.plan = [ReapItem(JOB, "pod1", "RUNNING", "why")]
    reap_fake.terminate_error = ComputeError("boom")
    result = runner.invoke(app, ["job", "reap"])
    assert result.exit_code == 1 and "FAILED to stop" in result.output


def test_reap_needs_s3_keys_message_is_a_clean_failure(reap_fake: ReapFake) -> None:
    def broken() -> list[ReapItem]:
        raise ComputeError("Can't check which jobs finished without S3 keys.")

    reap_fake.reap_plan = broken  # type: ignore[method-assign]
    result = runner.invoke(app, ["job", "reap"])
    assert result.exit_code == 1 and "S3 keys" in result.output


# ---- failure reporting -------------------------------------------------------------------

LOG = (
    "\n".join(f"line {i}" for i in range(1, 31))
    + "\nclick missing \x1b[31mred\x1b[0m [bold]x[/bold]"
)


def _failed(phase: str | None, code: int | None = 2, detail: str | None = None) -> JobStatus:
    return JobStatus(JOB, JobState.FAILED, exit_code=code, phase=phase, detail=detail)


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (_failed("install"), "install-failed"),
        (_failed("run", 1), "command-failed"),
        (_failed("install", 124, "timed out after 1 hours"), "timeout"),
        (_failed(None, None), "unknown"),
        (JobStatus(JOB, JobState.CANCELLED), "cancelled"),
    ],
)
def test_failure_kind(status: JobStatus, kind: str) -> None:
    assert job_cmd.failure_kind(status) == kind


def test_failure_tail_is_last_15_lines_cleaned_and_redacted(
    reap_fake: ReapFake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", "rpa_supersecretvalue12345")
    reap_fake.log_text = LOG + "\nkey rpa_supersecretvalue12345"
    reap_fake.statuses[JOB] = _failed("install")
    result = runner.invoke(app, ["job", "status", JOB, "--json"])
    failure = json.loads(result.stdout)["data"]["failure"]
    assert (failure["phase"], failure["exitCode"], failure["kind"]) == (
        "install",
        2,
        "install-failed",
    )
    assert reap_fake.log_tails[-1] == 15
    assert "\x1b" not in json.dumps(failure) and "rpa_supersecretvalue12345" not in json.dumps(
        failure
    )
    assert failure["logTail"][-1] == "key ***"


def test_status_human_shows_exit_code_class_tail_and_logs_hint(reap_fake: ReapFake) -> None:
    reap_fake.log_text = LOG
    reap_fake.statuses[JOB] = _failed("install")
    result = runner.invoke(app, ["job", "status", JOB])
    assert result.exit_code == 1
    out = result.output
    assert "the install step failed" in out and "exit code 2" in out
    assert "click missing red [bold]x[/bold]" in out  # escapes gone, markup printed literally
    assert f"chasm job logs {JOB}" in out


@pytest.mark.parametrize(
    ("status", "text"),
    [
        (_failed("run", 1), "the job's command failed"),
        (_failed("install", 124, "timed out after 1 hours"), "--max-hours limit"),
    ],
)
def test_wait_failure_report(reap_fake: ReapFake, status: JobStatus, text: str) -> None:
    reap_fake.log_text = "boom"
    reap_fake.statuses[JOB] = status
    result = runner.invoke(app, ["job", "wait", JOB])
    assert result.exit_code == 1 and text in result.output
    assert "boom" in result.output and f"chasm job logs {JOB}" in result.output


def test_wait_json_has_failure_object_and_success_has_null(reap_fake: ReapFake) -> None:
    reap_fake.log_text = "a\nb"
    reap_fake.statuses[JOB] = _failed("run", 7)
    data = json.loads(runner.invoke(app, ["job", "wait", JOB, "--json"]).stdout)["data"]
    assert data["failure"] == {
        "phase": "run",
        "exitCode": 7,
        "kind": "command-failed",
        "logTail": ["a", "b"],
    }
    reap_fake.statuses[JOB] = JobStatus(JOB, JobState.SUCCEEDED, exit_code=0)
    data = json.loads(runner.invoke(app, ["job", "wait", JOB, "--json"]).stdout)["data"]
    assert data["failure"] is None


def test_unreadable_log_still_reports_the_failure(reap_fake: ReapFake) -> None:
    def no_logs(job_id: str, *, tail: int | None = None) -> str:
        raise ComputeError("no S3 keys")

    reap_fake.logs = no_logs  # type: ignore[method-assign]
    reap_fake.statuses[JOB] = _failed("install")
    result = runner.invoke(app, ["job", "status", JOB])
    assert "no log lines could be read" in result.output and "exit code 2" in result.output
