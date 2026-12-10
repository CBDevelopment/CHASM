"""`chasm runpod setup`: output, JSON, exit codes, --write-env, never printing a secret."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import respx
from typer.testing import CliRunner

from chasm.cli import app
from chasm.setup.steps import API_BASE as API
from tests.test_setup_steps import GOOD_ENV, KEY, S3_ACCESS, S3_SECRET, VOLUME, FakeS3

runner = CliRunner()
CANARIES = (KEY, S3_ACCESS, S3_SECRET)


@pytest.fixture
def api() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.get(f"{API}/billing/balance").respond(json={"balance": 5})
        router.get(f"{API}/network-volumes").respond(
            json={"networkVolumes": [{"id": VOLUME, "name": "chasm", "dataCenter": "EU-RO-1"}]}
        )
        yield router


def configure(monkeypatch: pytest.MonkeyPatch, **overrides: str | None) -> None:
    env = {**GOOD_ENV, **overrides}
    for name in GOOD_ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        if value is not None:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        "chasm.compute.runpod.volume.make_s3_client", lambda dc, a, s: FakeS3(), raising=False
    )


def doc(result: Any) -> dict[str, Any]:
    assert result.stdout.strip().startswith("{"), result.stdout
    parsed: dict[str, Any] = json.loads(result.stdout)
    return parsed


def test_ready_human_output(api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> None:
    configure(monkeypatch)
    result = runner.invoke(app, ["runpod", "setup"])
    assert result.exit_code == 0, result.output
    assert "Ready" in result.stdout
    assert "--remote --year 2017 --limit 3 --dry-run" in result.stdout
    assert result.stdout.count("ok") >= 6


def test_ready_json(api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> None:
    configure(monkeypatch)
    result = runner.invoke(app, ["runpod", "setup", "--json"])
    assert result.exit_code == 0
    body = doc(result)
    assert body["command"] == "runpod setup" and body["schemaVersion"] == 1
    assert body["data"]["ready"] is True
    assert [s["id"] for s in body["data"]["steps"]][:3] == ["account", "api_key", "s3_keys"]
    assert all(s["status"] == "ok" for s in body["data"]["steps"] if s["required"])
    assert "--dry-run" in body["nextSteps"][0]
    step = body["data"]["steps"][0]
    assert set(step) == {
        "id", "title", "status", "detail", "requires", "required",
        "instructions", "fixCommand", "costNote",
    }  # fmt: skip


def test_unmet_exits_one_with_next_step(
    api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure(monkeypatch, CHASM_RUNPOD_VOLUME_ID=None)
    result = runner.invoke(app, ["runpod", "setup", "--json"])
    assert result.exit_code == 1
    body = doc(result)
    assert body["data"]["ready"] is False
    by_id = {s["id"]: s for s in body["data"]["steps"]}
    assert by_id["volume"]["status"] == "missing"
    assert by_id["s3_access"]["status"] == "blocked"
    assert body["nextSteps"][0].startswith("chasm runpod volume create")


def test_human_output_explains_only_the_first_unmet_step(
    api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure(monkeypatch, CHASM_RUNPOD_VOLUME_ID=None, CHASM_RUNPOD_S3_SECRET_KEY=None)
    result = runner.invoke(app, ["runpod", "setup"])
    assert result.exit_code == 1
    assert "Next: S3 API keys for the volume" in result.stdout
    assert "console.runpod.io/user/credentials" in result.stdout
    assert "chasm runpod volume create" not in result.stdout  # a later step: named only
    assert "Still to do after that: volume" in result.stdout
    assert "<paste from the console>" in result.stdout


def test_no_api_key_makes_no_network_calls_and_explains(
    api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure(monkeypatch, RUNPOD_API_KEY=None)
    result = runner.invoke(app, ["runpod", "setup"])
    assert result.exit_code == 1
    assert api.calls.call_count == 0
    assert "RUNPOD_API_KEY is not set" in result.stdout


def test_bad_flag_is_a_usage_error() -> None:
    result = runner.invoke(app, ["runpod", "setup", "--nope"])
    assert result.exit_code == 2
    assert runner.invoke(app, ["runpod"]).exit_code == 0  # bare group prints help


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("scenario", ["ready", "no_volume", "bad_s3"])
def test_canary_secrets_are_never_printed(
    api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, as_json: bool, scenario: str
) -> None:
    overrides: dict[str, str | None] = {}
    if scenario == "no_volume":
        overrides["CHASM_RUNPOD_VOLUME_ID"] = None
    if scenario == "bad_s3":
        overrides["CHASM_RUNPOD_S3_SECRET_KEY"] = KEY  # wrong shape: must not be echoed
    configure(monkeypatch, **overrides)
    args = ["runpod", "setup", *(["--json"] if as_json else [])]
    result = runner.invoke(app, args)
    text = result.stdout + result.stderr
    for canary in CANARIES:
        assert canary not in text
    assert all(call.request.headers["Authorization"] == f"Bearer {KEY}" for call in api.calls)


def test_a_key_in_the_env_file_is_used_but_never_printed(
    api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, RUNPOD_API_KEY=None)
    dotenv = tmp_path / "my.env"
    dotenv.write_text(f"RUNPOD_API_KEY = {KEY}\n", encoding="utf-8")
    monkeypatch.setenv("CHASM_ENV_FILE", str(dotenv))
    result = runner.invoke(app, ["runpod", "setup", "--json"])
    assert KEY not in result.stdout + result.stderr
    steps = {s["id"]: s["status"] for s in doc(result)["data"]["steps"]}
    assert steps["api_key"] == "ok"


# ---- --write-env ---------------------------------------------------------------------------


def test_write_env_appends_only_missing_non_secrets(
    api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, CHASM_RUNPOD_VOLUME_ID=None, CHASM_RUNPOD_DATACENTER=None)
    dotenv = tmp_path / ".env"
    original = "# mine\nRUNPOD_API_KEY = keepme\nCHASM_RUNPOD_DATACENTER=EU-RO-1"  # no trailing \n
    dotenv.write_text(original, encoding="utf-8")
    monkeypatch.setenv("CHASM_ENV_FILE", str(dotenv))
    monkeypatch.setenv("CHASM_RUNPOD_DATACENTER", "EU-RO-1")
    result = runner.invoke(app, ["runpod", "setup", "--write-env", "--yes", "--json"])
    written = dotenv.read_text(encoding="utf-8")
    assert written.startswith(original)  # existing lines untouched
    assert written == original + f"\nCHASM_RUNPOD_VOLUME_ID = {VOLUME}\n"
    assert doc(result)["data"]["envWritten"] == ["CHASM_RUNPOD_VOLUME_ID"]
    for secret_name in ("S3_SECRET_KEY", "S3_ACCESS_KEY"):
        assert secret_name not in written.replace("RUNPOD_API_KEY = keepme", "")
    # idempotent
    again = runner.invoke(app, ["runpod", "setup", "--write-env", "--yes", "--json"])
    assert dotenv.read_text(encoding="utf-8") == written
    assert doc(again)["data"]["envWritten"] == []


def test_write_env_creates_the_file(
    api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, CHASM_RUNPOD_VOLUME_ID=None, CHASM_RUNPOD_DATACENTER=None)
    dotenv = tmp_path / "new.env"
    monkeypatch.setenv("CHASM_ENV_FILE", str(dotenv))
    runner.invoke(app, ["runpod", "setup", "--write-env", "--yes"])
    assert dotenv.read_text(encoding="utf-8") == (
        f"CHASM_RUNPOD_VOLUME_ID={VOLUME}\nCHASM_RUNPOD_DATACENTER=EU-RO-1\n"
    )


def test_write_env_needs_confirmation_when_not_a_terminal(
    api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, CHASM_RUNPOD_VOLUME_ID=None)
    dotenv = tmp_path / ".env"
    monkeypatch.setenv("CHASM_ENV_FILE", str(dotenv))
    result = runner.invoke(app, ["runpod", "setup", "--write-env"])
    assert result.exit_code == 1 and "--yes" in result.stderr
    assert not dotenv.exists()
    json_result = runner.invoke(app, ["runpod", "setup", "--write-env", "--json"])
    assert json_result.exit_code == 1 and not dotenv.exists()


def test_write_env_without_a_known_volume_writes_nothing(
    api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, CHASM_RUNPOD_VOLUME_ID=None)
    api.get(f"{API}/network-volumes").respond(json={"networkVolumes": []})
    dotenv = tmp_path / ".env"
    monkeypatch.setenv("CHASM_ENV_FILE", str(dotenv))
    result = runner.invoke(app, ["runpod", "setup", "--write-env", "--yes"])
    assert result.exit_code == 1 and not dotenv.exists()


def test_without_write_env_nothing_is_written(
    api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, CHASM_RUNPOD_VOLUME_ID=None)
    dotenv = tmp_path / ".env"
    monkeypatch.setenv("CHASM_ENV_FILE", str(dotenv))
    runner.invoke(app, ["runpod", "setup", "--yes"])
    assert not dotenv.exists()
    assert {c.request.method for c in api.calls} <= {"GET"}
