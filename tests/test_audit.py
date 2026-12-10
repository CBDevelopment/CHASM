"""The audit log: two-phase records, no secrets, fail closed, CHASM_HOME."""

import json
import os
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from chasm.compute import audit
from chasm.compute.audit import AuditError, AuditLog
from chasm.compute.spec import JobSpec, VolumeRef

NOW = datetime(2026, 12, 9, 1, 43, 5, tzinfo=UTC)


def records(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def log(tmp_path: Path) -> AuditLog:
    return AuditLog(tmp_path / "audit", clock=lambda: NOW)


def spec(**kw: object) -> JobSpec:
    base: dict[str, object] = {
        "name": "sam",
        "command": ("chasm", "sam", "process-swpc", "{output}"),
        "gpu_types": ("NVIDIA A40",),
        "volume": VolumeRef("vol123", "EU-RO-1"),
        "env": {"GITHUB_TOKEN": "ghp_SECRETVALUE", "HF_HOME": "/workspace/hf"},
        "install": "chasm-2026[ml] @ git+https://${GITHUB_TOKEN}@github.com/o/r.git",
        "max_hours": 12.0,
    }
    base.update(kw)
    return JobSpec(**base)  # type: ignore[arg-type]


# ---- CHASM_HOME ------------------------------------------------------------------------


def test_home_defaults_to_dot_chasm_and_honours_the_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("CHASM_HOME", raising=False)
    assert audit.home() == Path.home() / ".chasm"
    monkeypatch.setenv("CHASM_HOME", str(tmp_path / "elsewhere"))
    assert audit.home() == tmp_path / "elsewhere"
    assert audit.state_dir() == tmp_path / "elsewhere" / "state"
    assert audit.audit_dir() == tmp_path / "elsewhere" / "state" / "audit"


def test_tests_never_see_the_real_home(chasm_home: Path) -> None:
    """The autouse fixture in conftest keeps every test out of ~/.chasm."""
    assert audit.home() == chasm_home
    assert chasm_home != Path.home() / ".chasm"


# ---- two phases ------------------------------------------------------------------------


def test_begin_then_finish_share_an_id_and_are_day_bucketed(log: AuditLog, tmp_path: Path) -> None:
    rid = log.begin("job submit", {"name": "sam"})
    log.finish(rid, "launched", {"jobId": "J", "podId": "P"})
    day_file = tmp_path / "audit" / "2026-12-09.jsonl"
    first, second = records(day_file)
    assert first["id"] == second["id"] == rid
    assert (first["phase"], second["phase"]) == ("pending", "launched")
    assert first["command"] == second["command"] == "job submit"
    assert first["ts"] == "2026-12-09T01:43:05Z"
    assert second["jobId"] == "J"


def test_a_new_day_goes_to_a_new_file(tmp_path: Path) -> None:
    times = iter(
        [
            datetime(2026, 12, 9, 23, 59, 59, tzinfo=UTC),
            datetime(2026, 12, 10, 0, 0, 1, tzinfo=UTC),
        ]
    )
    log = AuditLog(tmp_path / "audit", clock=lambda: next(times))
    rid = log.begin("job submit", {})
    log.finish(rid, "failed", {"error": "x"})
    assert sorted(p.name for p in (tmp_path / "audit").iterdir()) == [
        "2026-12-09.jsonl",
        "2026-12-10.jsonl",
    ]


def test_records_are_appended_never_rewritten(log: AuditLog, tmp_path: Path) -> None:
    day_file = tmp_path / "audit" / "2026-12-09.jsonl"
    log.begin("job submit", {"n": 1})
    before = day_file.read_bytes()
    log.begin("job cancel", {"n": 2})
    assert day_file.read_bytes().startswith(before)
    assert len(records(day_file)) == 2


def test_begin_is_on_disk_before_it_returns(log: AuditLog, tmp_path: Path) -> None:
    """A process killed right after begin() must find the pending record on disk."""
    log.begin("job submit", {"name": "sam"})
    (rec,) = records(tmp_path / "audit" / "2026-12-09.jsonl")
    assert rec["phase"] == "pending"


def test_finish_rejects_pending_and_unknown_phases(log: AuditLog) -> None:
    rid = log.begin("job submit", {})
    for phase in ("pending", "exploded"):
        with pytest.raises(ValueError, match="phase"):
            log.finish(rid, phase)


def test_default_directory_comes_from_chasm_home(chasm_home: Path) -> None:
    rid = AuditLog().begin("job submit", {})
    files = list((chasm_home / "state" / "audit").glob("*.jsonl"))
    assert len(files) == 1
    assert records(files[0])[0]["id"] == rid


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_file_and_directory_are_private(log: AuditLog, tmp_path: Path) -> None:
    log.begin("job submit", {})
    directory = tmp_path / "audit"
    day_file = directory / "2026-12-09.jsonl"
    assert stat.S_IMODE(day_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700


# ---- secrets ---------------------------------------------------------------------------


def test_submit_payload_records_env_keys_never_values() -> None:
    payload = audit.submit_payload(spec(), price_per_hour=(0.59, 0.89), worst_case_cost=10.68)
    text = json.dumps(payload)
    assert payload["envKeys"] == ["GITHUB_TOKEN", "HF_HOME"]
    assert "ghp_SECRETVALUE" not in text
    assert "/workspace/hf" not in text
    assert payload["gpuTypes"] == ["NVIDIA A40"]
    assert payload["maxHours"] == 12.0
    assert payload["volumeId"] == "vol123"
    assert payload["pricePerHour"] == {"min": 0.59, "max": 0.89}
    assert payload["worstCaseCost"] == 10.68
    assert payload["dryRun"] is False


def test_variable_references_are_kept_but_literal_tokens_are_redacted() -> None:
    kept = "pkg @ git+https://${GITHUB_TOKEN}@github.com/o/r.git"
    assert audit.redact(kept) == kept
    assert audit.redact("git+https://$TOKEN@github.com/o/r.git").count("$TOKEN") == 1
    for secret_url in (
        "git+https://ghp_abc123@github.com/o/r.git",
        "https://user:hunter2@example.com/x",
    ):
        redacted = audit.redact(secret_url)
        assert "ghp_abc123" not in redacted
        assert "hunter2" not in redacted
        assert "***@" in redacted


def test_a_literal_token_in_the_install_line_never_reaches_the_file(
    log: AuditLog, tmp_path: Path
) -> None:
    leaky = spec(install="chasm-2026 @ git+https://ghp_LEAKED@github.com/o/r.git")
    log.begin("job submit", audit.submit_payload(leaky))
    on_disk = (tmp_path / "audit" / "2026-12-09.jsonl").read_text(encoding="utf-8")
    assert "ghp_LEAKED" not in on_disk
    assert "github.com/o/r.git" in on_disk


def test_scrub_applies_to_any_payload_value(log: AuditLog, tmp_path: Path) -> None:
    log.begin(
        "job submit", {"note": ["see https://tok123@host/x"], "nested": {"u": "https://a:b@h"}}
    )
    on_disk = (tmp_path / "audit" / "2026-12-09.jsonl").read_text(encoding="utf-8")
    assert "tok123" not in on_disk
    assert "a:b@" not in on_disk


def test_unicode_and_newlines_stay_one_valid_line(log: AuditLog, tmp_path: Path) -> None:
    log.begin("job submit", {"command": ["echo", "naïve\nline", "\x1b[2J"]})
    lines = (tmp_path / "audit" / "2026-12-09.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["argv"][1] == "naïve\nline"


# ---- fail closed -----------------------------------------------------------------------


def test_an_unwritable_log_raises_audit_error(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("a file where the directory should be")
    broken = AuditLog(blocker / "audit", clock=lambda: NOW)
    with pytest.raises(AuditError, match="audit log"):
        broken.begin("job submit", {})


def test_audit_error_is_a_compute_error() -> None:
    from chasm.compute import ComputeError

    assert issubclass(AuditError, ComputeError)


def test_fsync_is_called_so_begin_survives_a_crash(
    log: AuditLog, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[int] = []
    real = os.fsync

    def spy(fd: int) -> None:
        synced.append(fd)
        real(fd)

    monkeypatch.setattr(os, "fsync", spy)
    log.begin("job submit", {})
    assert synced


def test_payload_command_does_not_replace_the_cli_command(log: AuditLog, tmp_path: Path) -> None:
    log.begin("job submit", {"command": ["python", "-c", "1"]})
    rec = json.loads(
        (tmp_path / "audit" / "2026-12-09.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert rec["command"] == "job submit" and rec["argv"] == ["python", "-c", "1"]
