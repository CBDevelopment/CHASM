"""Secrets never reach the terminal: errors, warnings, remote text, JSON, logs, exceptions."""

import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chasm import secrets, ui
from chasm.cli import app

# Canaries: realistic shapes, obviously fake values.
S3_SECRET = "rps_CANARYSECRETVALUE0123456789ABCDEF"
S3_ACCESS = "user_CANARYACCESSVALUE0123456789"
API_KEY = "CANARYAPIKEYVALUE-not-a-real-key-123"
GH_TOKEN = "ghp_CANARYGITHUBTOKEN0123456789ABCDEFGHIJ"

runner = CliRunner()


@pytest.fixture(autouse=True)
def canary_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHASM_RUNPOD_S3_SECRET_KEY", S3_SECRET)
    monkeypatch.setenv("CHASM_RUNPOD_S3_ACCESS_KEY", S3_ACCESS)
    monkeypatch.setenv("RUNPOD_API_KEY", API_KEY)
    monkeypatch.setenv("GITHUB_TOKEN", GH_TOKEN)
    monkeypatch.setattr(secrets, "_registered", set())


ALL = [S3_SECRET, S3_ACCESS, API_KEY, GH_TOKEN]


def assert_clean(text: str) -> None:
    for canary in ALL:
        assert canary not in text, f"{canary[:8]}... leaked"


# ---- redact() ---------------------------------------------------------------------------


@pytest.mark.parametrize("canary", ALL)
def test_known_env_values_are_masked(canary: str) -> None:
    assert secrets.redact(f"boom: {canary} failed") == "boom: *** failed"


def test_longest_secret_is_masked_first() -> None:
    secrets.register_secret(S3_SECRET + "EXTRA")
    assert secrets.redact(f"x {S3_SECRET}EXTRA y") == "x *** y"


def test_registered_secrets_are_masked_and_short_ones_ignored() -> None:
    secrets.register_secret("a-registered-secret-value")
    secrets.register_secret("abc")  # too short: would mangle ordinary words
    secrets.register_secret("")
    secrets.register_secret(None)
    assert secrets.redact("see a-registered-secret-value and abc") == "see *** and abc"


@pytest.mark.parametrize(
    ("text", "leaked"),
    [
        ("key rps_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123 here", "rps_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123"),
        ("id user_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123", "user_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123"),
        ("k rpa_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123", "rpa_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123"),
        ("t ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"),
        ("Authorization: Bearer abc123.def456-ghi789", "abc123.def456-ghi789"),
        ("authorization: bearer abc123def456", "abc123def456"),
        ("pip install git+https://SECRETTOKEN@github.com/o/r.git", "SECRETTOKEN"),
        ("https://user:hunter2hunter2@example.com/x", "hunter2hunter2"),
    ],
)
def test_credential_shapes_are_masked_even_when_unknown(text: str, leaked: str) -> None:
    clean = secrets.redact(text)
    assert leaked not in clean
    assert "***" in clean


@pytest.mark.parametrize(
    "text",
    [
        "pip install 'chasm-2026[ml] @ git+https://${GITHUB_TOKEN}@github.com/o/r.git'",
        "listening on http://127.0.0.1:8765/api",
        "https://api.runpod.io/v2/pods",
        "a user_name and a short user_id are fine",
        "nothing secret here",
    ],
)
def test_ordinary_text_is_untouched(text: str) -> None:
    assert secrets.redact(text) == text


def test_redact_does_not_mangle_when_no_secrets_are_set(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in secrets.SECRET_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    assert secrets.redact("plain text") == "plain text"


# ---- every output path ------------------------------------------------------------------


def test_error_warning_and_fail_messages(capsys: pytest.CaptureFixture[str]) -> None:
    ui.error(f"S3 said: bad key {S3_SECRET}")
    ui.warn(f"using {API_KEY} (check it)")
    with pytest.raises(Exception):  # noqa: B017  (typer.Exit)
        raise ui.fail(f"token {GH_TOKEN} rejected")
    captured = capsys.readouterr()
    assert_clean(captured.out + captured.err)
    assert "***" in captured.err


def test_remote_text_through_safe_text() -> None:
    """Pod logs and API error bodies print via safe_text; they may echo credentials."""
    assert_clean(ui.safe_text(f"env dump: KEY={S3_SECRET}\x1b[31m red {S3_ACCESS}"))


def test_secret_split_by_a_control_character_is_still_masked() -> None:
    sneaky = S3_SECRET[:12] + "\x1b[0m" + S3_SECRET[12:]
    assert S3_SECRET not in ui.safe_text(sneaky)
    assert "CANARYSECRETVALUE" not in ui.safe_text(sneaky)


def test_json_documents(capsys: pytest.CaptureFixture[str]) -> None:
    ui.emit_json("x", {"detail": f"failed with {S3_SECRET}", "nested": {"k": [API_KEY]}}, [])
    text = capsys.readouterr().out
    assert_clean(text)
    doc = json.loads(text)  # still valid JSON after redaction
    assert doc["data"]["detail"] == "failed with ***"


def test_a_library_error_that_echoes_a_key_is_masked_by_a_real_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """boto3 and httpx put credentials in their messages; the command's error path must mask."""
    from chasm.compute.base import ComputeError

    def boom() -> None:
        raise ComputeError(f"S3 rejected {S3_ACCESS}:{S3_SECRET} (Authorization: Bearer {API_KEY})")

    monkeypatch.setattr("chasm.compute.runpod.backend.make_backend", boom)
    result = runner.invoke(app, ["job", "list"])
    assert result.exit_code == 1
    assert_clean(result.stdout + result.stderr)
    assert "S3 rejected" in result.stderr  # the useful part of the message survives


# ---- logging ----------------------------------------------------------------------------


@pytest.fixture
def redacting_handler() -> Iterator[logging.Handler]:
    class Capture(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.lines: list[str] = []

        def emit(self, record: logging.LogRecord) -> None:
            text = record.getMessage()
            if record.exc_text:
                text += "\n" + record.exc_text
            elif record.exc_info:
                text += "\n" + logging.Formatter().formatException(record.exc_info)
            self.lines.append(text)

    handler = Capture()
    root = logging.getLogger()
    root.addHandler(handler)
    old_level = root.level
    root.setLevel(logging.DEBUG)
    secrets.install_log_redaction()
    yield handler
    root.removeHandler(handler)
    root.setLevel(old_level)


def test_log_messages_are_redacted(redacting_handler: logging.Handler) -> None:
    logging.getLogger("x").warning("calling with %s and %s", S3_SECRET, API_KEY)
    logging.getLogger("x").info(f"f-string {GH_TOKEN}")
    text = "\n".join(redacting_handler.lines)  # type: ignore[attr-defined]
    assert_clean(text)
    assert "***" in text


def test_log_tracebacks_are_redacted(redacting_handler: logging.Handler) -> None:
    try:
        raise ValueError(f"boto said {S3_SECRET}")
    except ValueError:
        logging.getLogger("x").exception("it failed")
    assert_clean("\n".join(redacting_handler.lines))  # type: ignore[attr-defined]


def test_install_is_idempotent() -> None:
    handler = logging.StreamHandler()
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        secrets.install_log_redaction()
        secrets.install_log_redaction()
        assert len([f for f in handler.filters if isinstance(f, secrets._RedactFilter)]) == 1
    finally:
        root.removeHandler(handler)


# ---- the whole CLI ----------------------------------------------------------------------


def test_the_cli_installs_redaction_and_reads_no_dotenv_in_tests(tmp_path: Path) -> None:
    """The root callback runs the loader; conftest points it at a missing file."""
    assert not Path(os.environ["CHASM_ENV_FILE"]).exists()
    result = runner.invoke(app, ["schema", "job", "status"])
    assert result.exit_code == 0
    assert_clean(result.stdout + result.stderr)
