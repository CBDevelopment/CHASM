"""Killswitch and audit wiring for `job submit` / `job cancel`."""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from chasm.cli import app
from chasm.commands import job as job_cmd
from chasm.compute import ComputeError, JobSpec
from chasm.compute.runpod.api import PodInfo
from chasm.compute.runpod.config import RunpodConfig

runner = CliRunner()
SUBMIT = ["job", "submit", "-g", "NVIDIA A40", "--no-install", "--yes", "--", "python", "-c", "1"]


class Fake:
    name = "runpod"

    def __init__(self) -> None:
        self.config = RunpodConfig(volume_id="vol123", datacenter="EU-RO-1")
        self.launched: list[JobSpec] = []
        self.cancelled: list[str] = []
        self.fail: str | None = None

    def gpu_offers(self, **_: Any) -> list[Any]:
        return []

    def launch(self, spec: JobSpec, *, queue: bool = False) -> tuple[str, PodInfo]:
        if self.fail:
            raise ComputeError(self.fail)
        self.launched.append(spec)
        return "job-1", PodInfo(id="pod1", name="job-1", status="RUNNING", cost=0.5)

    def cancel(self, job_id: str) -> None:
        if self.fail:
            raise ComputeError(self.fail)
        self.cancelled.append(job_id)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Fake:
    f = Fake()
    monkeypatch.setattr(job_cmd, "get_backend", lambda provider=None: f)
    return f


def audit_records(home: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for f in sorted((home / "state" / "audit").glob("*.jsonl")):
        out += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
    return out


def test_submit_writes_pending_then_launched(fake: Fake, chasm_home: Path) -> None:
    result = runner.invoke(app, SUBMIT)
    assert result.exit_code == 0, result.output
    pending, launched = audit_records(chasm_home)
    assert pending["phase"] == "pending" and launched["phase"] == "launched"
    assert pending["id"] == launched["id"]
    assert launched["jobId"] == "job-1" and launched["podId"] == "pod1"
    assert pending["command"] == "job submit" and pending["argv"] == ["python", "-c", "1"]


def test_submit_audit_never_holds_env_values(
    fake: Fake, chasm_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MY_TOKEN", "ghp_TOPSECRET")
    result = runner.invoke(
        app, [*SUBMIT[:6], "--pass-env", "MY_TOKEN", "-e", "A=sekrit", *SUBMIT[6:]]
    )
    assert result.exit_code == 0, result.output
    text = "".join(f.read_text() for f in (chasm_home / "state" / "audit").glob("*.jsonl"))
    assert "ghp_TOPSECRET" not in text and "sekrit" not in text
    assert "MY_TOKEN" in text


def test_failed_launch_is_recorded_as_failed(fake: Fake, chasm_home: Path) -> None:
    fake.fail = "no capacity"
    result = runner.invoke(app, SUBMIT)
    assert result.exit_code == 1
    phases = [r["phase"] for r in audit_records(chasm_home)]
    assert phases == ["pending", "failed"]


def test_unwritable_audit_log_blocks_the_launch(
    fake: Fake, chasm_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = chasm_home / "blocked"
    blocker.write_text("a file")
    monkeypatch.setenv("CHASM_HOME", str(blocker))
    result = runner.invoke(app, SUBMIT)
    assert result.exit_code == 1
    assert fake.launched == []
    assert "audit" in result.stderr.lower()


def test_dry_run_is_not_audited_and_not_blocked(
    fake: Fake, chasm_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHASM_GPU_DISABLE", "1")
    result = runner.invoke(app, [*SUBMIT[:-4], "--dry-run", "--", "python", "-c", "1"])
    assert result.exit_code == 0, result.output
    assert audit_records(chasm_home) == [] and fake.launched == []


@pytest.mark.parametrize("value", ["1", "true", "YES"])
def test_env_killswitch_blocks_submit_before_audit(
    fake: Fake, chasm_home: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("CHASM_GPU_DISABLE", value)
    result = runner.invoke(app, SUBMIT)
    assert result.exit_code == 1
    assert "CHASM_GPU_DISABLE" in result.stderr
    assert fake.launched == [] and audit_records(chasm_home) == []


def test_file_killswitch_blocks_submit_and_names_the_file(fake: Fake, chasm_home: Path) -> None:
    (chasm_home / "DISABLE_GPU").write_text("")
    result = runner.invoke(app, SUBMIT)
    assert result.exit_code == 1
    assert "DISABLE_GPU" in result.stderr
    assert fake.launched == []


def test_falsy_env_value_does_not_trigger(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHASM_GPU_DISABLE", "0")
    assert runner.invoke(app, SUBMIT).exit_code == 0


def test_killswitch_never_blocks_cancel(
    fake: Fake, chasm_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHASM_GPU_DISABLE", "1")
    (chasm_home / "DISABLE_GPU").write_text("")
    result = runner.invoke(app, ["job", "cancel", "job-1", "--yes"])
    assert result.exit_code == 0, result.output
    assert fake.cancelled == ["job-1"]


def test_cancel_is_audited(fake: Fake, chasm_home: Path) -> None:
    assert runner.invoke(app, ["job", "cancel", "job-1", "--yes"]).exit_code == 0
    recs = audit_records(chasm_home)
    assert [r["phase"] for r in recs] == ["pending", "cancelled"]
    assert recs[0]["command"] == "job cancel" and recs[0]["jobId"] == "job-1"


def test_failed_cancel_is_recorded(fake: Fake, chasm_home: Path) -> None:
    fake.fail = "no running pod"
    assert runner.invoke(app, ["job", "cancel", "job-1", "--yes"]).exit_code == 1
    assert [r["phase"] for r in audit_records(chasm_home)] == ["pending", "failed"]


def test_cancel_still_happens_when_the_log_is_unwritable(
    fake: Fake, chasm_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = chasm_home / "blocked"
    blocker.write_text("a file")
    monkeypatch.setenv("CHASM_HOME", str(blocker))
    result = runner.invoke(app, ["job", "cancel", "job-1", "--yes"])
    assert result.exit_code == 0
    assert fake.cancelled == ["job-1"]
