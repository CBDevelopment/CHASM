"""`chasm runpod volume list|create` with a fake API: nothing is created, no network."""

import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

pytest.importorskip("boto3")

from chasm import contract
from chasm.cli import app
from chasm.commands import runpod as runpod_cmd
from chasm.compute import ComputeError
from chasm.compute.runpod.api import VolumeInfo
from tests.test_json_contract import check_fields

runner = CliRunner()


class FakeApi:
    def __init__(self) -> None:
        self.volumes = [
            VolumeInfo("v1", "dagger", 20, "EU-RO-1", "STANDARD"),
            VolumeInfo("v2", "old", 10, "CA-MTL-1", "STANDARD"),
        ]
        self.created: list[tuple[str, int, str]] = []
        self.error: ComputeError | None = None
        self.closed = 0

    def list_volumes(self) -> list[VolumeInfo]:
        if self.error:
            raise self.error
        return list(self.volumes)

    def create_volume(self, name: str, size_gb: int, datacenter: str) -> VolumeInfo:
        if self.error:
            raise self.error
        self.created.append((name, size_gb, datacenter))
        return VolumeInfo("newvol", name, size_gb, datacenter, "STANDARD")

    def close(self) -> None:
        self.closed += 1


@pytest.fixture(autouse=True)
def wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runpod_cmd, "console", Console(width=300))
    monkeypatch.delenv("CHASM_RUNPOD_VOLUME_ID", raising=False)


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    fake = FakeApi()
    monkeypatch.setattr(runpod_cmd, "_api", lambda: fake)
    return fake


def audit_records(home: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for f in sorted((home / "state" / "audit").glob("*.jsonl")):
        out += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
    return out


CREATE = [
    "runpod",
    "volume",
    "create",
    "--name",
    "chasm",
    "--size",
    "10",
    "--datacenter",
    "EU-RO-1",
]


# ---- list -------------------------------------------------------------------------------


def test_list_flags_volumes_without_s3(api: FakeApi, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHASM_RUNPOD_VOLUME_ID", "v1")
    result = runner.invoke(app, ["runpod", "volume", "list"])
    assert result.exit_code == 0, result.output
    assert "v1 (selected)" in result.output
    assert "no S3 API in this datacenter" in result.output  # the CA-MTL-1 volume
    assert "can't upload" in result.output  # and the warning explains the consequence


def test_list_json(api: FakeApi, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHASM_RUNPOD_VOLUME_ID", "v1")
    result = runner.invoke(app, ["runpod", "volume", "list", "--json"])
    vols = json.loads(result.stdout)["data"]["volumes"]
    assert [(v["id"], v["s3Supported"], v["configured"]) for v in vols] == [
        ("v1", True, True),
        ("v2", False, False),
    ]
    assert api.closed == 1


def test_ls_is_a_hidden_alias(api: FakeApi) -> None:
    assert runner.invoke(app, ["runpod", "volume", "ls"]).exit_code == 0
    assert (
        "ls" not in runner.invoke(app, ["runpod", "volume", "--help"]).stdout.split("Commands")[-1]
    )


def test_list_empty(api: FakeApi) -> None:
    api.volumes = []
    result = runner.invoke(app, ["runpod", "volume", "list"])
    assert result.exit_code == 0 and "No network volumes" in result.output


def test_list_api_error(api: FakeApi) -> None:
    api.error = ComputeError("Runpod API 401: nope")
    result = runner.invoke(app, ["runpod", "volume", "list"])
    assert result.exit_code == 1 and "401" in result.output


# ---- create -----------------------------------------------------------------------------


def test_create_shows_estimate_audits_and_prints_env(api: FakeApi, chasm_home: Path) -> None:
    result = runner.invoke(app, [*CREATE, "--yes"])
    assert result.exit_code == 0, result.output
    assert api.created == [("chasm", 10, "EU-RO-1")]
    assert "$0.70/month" in result.output and "estimate" in result.output
    assert "CHASM_RUNPOD_VOLUME_ID=newvol" in result.output
    assert "CHASM_RUNPOD_DATACENTER=EU-RO-1" in result.output
    pending, created = audit_records(chasm_home)
    assert (pending["phase"], pending["command"]) == ("pending", "runpod volume create")
    assert created["phase"] == "created" and created["volumeId"] == "newvol"


def test_create_dry_run_creates_and_records_nothing(api: FakeApi, chasm_home: Path) -> None:
    result = runner.invoke(app, [*CREATE, "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["data"]
    assert data["dryRun"] is True and data["created"] is False
    assert data["estimatedMonthlyCost"] == 0.7
    assert api.created == [] and audit_records(chasm_home) == []


def test_create_needs_confirmation_without_a_terminal(api: FakeApi) -> None:
    result = runner.invoke(app, CREATE)
    assert result.exit_code == 1 and "--yes" in result.output
    assert api.created == []


def test_create_json_never_prompts(api: FakeApi) -> None:
    result = runner.invoke(app, [*CREATE, "--json"])
    assert result.exit_code == 1 and "never prompts" in result.output
    assert api.created == []


@pytest.mark.usefixtures("interactive")
def test_create_asks_and_no_means_no(api: FakeApi) -> None:
    assert runner.invoke(app, CREATE, input="n\n").exit_code == 1
    assert api.created == []
    assert runner.invoke(app, CREATE, input="y\n").exit_code == 0
    assert len(api.created) == 1


@pytest.mark.parametrize("dc", ["CA-MTL-1", "EU-SE-1", "nowhere"])
def test_create_refuses_datacenters_without_s3(api: FakeApi, dc: str, chasm_home: Path) -> None:
    args = [
        "runpod",
        "volume",
        "create",
        "--name",
        "x",
        "--size",
        "10",
        "--datacenter",
        dc,
        "--yes",
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "S3 API is not available" in result.output and "EU-RO-1" in result.output
    assert api.created == [] and audit_records(chasm_home) == []


def test_create_accepts_lowercase_datacenter(api: FakeApi) -> None:
    args = ["runpod", "volume", "create", "--name", "x", "--size", "10", "--datacenter", "us-ks-2"]
    assert runner.invoke(app, [*args, "--yes"]).exit_code == 0
    assert api.created == [("x", 10, "US-KS-2")]


@pytest.mark.parametrize("size", ["9", "4097", "abc"])
def test_create_size_limits_are_usage_errors(api: FakeApi, size: str) -> None:
    args = ["runpod", "volume", "create", "--name", "x", "--size", size, "--datacenter", "EU-RO-1"]
    assert runner.invoke(app, [*args, "--yes"]).exit_code == 2
    assert api.created == []


def test_killswitch_blocks_create_before_anything_is_recorded(
    api: FakeApi, chasm_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHASM_GPU_DISABLE", "1")
    result = runner.invoke(app, [*CREATE, "--yes"])
    assert result.exit_code == 1 and "disabled" in result.output
    assert api.created == [] and audit_records(chasm_home) == []


def test_unwritable_audit_log_blocks_create(
    api: FakeApi, chasm_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = chasm_home / "blocked"
    blocker.write_text("a file")
    monkeypatch.setenv("CHASM_HOME", str(blocker))
    result = runner.invoke(app, [*CREATE, "--yes"])
    assert result.exit_code == 1 and "audit" in result.stderr.lower()
    assert api.created == []


def test_failed_create_is_recorded_as_failed(api: FakeApi, chasm_home: Path) -> None:
    api.error = ComputeError("Runpod API 409: volume limit reached")
    result = runner.invoke(app, [*CREATE, "--yes"])
    assert result.exit_code == 1 and "volume limit" in result.output
    assert [r["phase"] for r in audit_records(chasm_home)] == ["pending", "failed"]
    assert api.closed == 1


def test_json_shapes_match_the_contract(api: FakeApi) -> None:
    for path, args in (
        ("runpod volume list", ["runpod", "volume", "list", "--json"]),
        ("runpod volume create", [*CREATE, "--dry-run", "--json"]),
        ("runpod volume create", [*CREATE, "--yes", "--json"]),
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        check_fields(json.loads(result.stdout)["data"], contract.CONTRACT[path].data, path)
