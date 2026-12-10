"""The `.env` reader: syntax, precedence, the allowlist, and that it never leaks a value."""

import logging
from pathlib import Path

import pytest

from chasm import settings
from chasm.settings import EnvLoad, is_allowed, load_env_file, parse_env_text

CANARY = "rps_CANARYSECRETVALUE0123456789"


def write(tmp_path: Path, text: str | bytes, name: str = ".env") -> Path:
    path = tmp_path / name
    path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return path


# ---- syntax -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("CHASM_A=1", "1"),
        ("export CHASM_A=1", "1"),
        ("CHASM_A = 1", "1"),  # spaces around =, as users write it
        ("  CHASM_A   =   spaced value  ", "spaced value"),
        ('CHASM_A="quoted value"', "quoted value"),
        ("CHASM_A='single quoted'", "single quoted"),
        ('CHASM_A="has # hash"', "has # hash"),
        ("CHASM_A=value # a comment", "value"),
        ("CHASM_A=va#lue", "va#lue"),  # no whitespace before #: part of the value
        ('CHASM_A="x" # trailing comment', "x"),
        ('CHASM_A="line\\nbreak"', "line\nbreak"),
        ("CHASM_A='no\\nescape'", "no\\nescape"),
        ("CHASM_A=", ""),
        ('CHASM_A=""', ""),
        ("CHASM_A=a=b=c", "a=b=c"),
        ("export   CHASM_A=1", "1"),
    ],
)
def test_value_syntaxes(line: str, expected: str) -> None:
    pairs, bad = parse_env_text(line)
    assert (pairs, bad) == ([("CHASM_A", expected)], [])


def test_comments_blank_lines_crlf_and_bom() -> None:
    text = "﻿# header\r\n\r\nCHASM_A=1\r\n   \r\n# CHASM_B=2\r\nCHASM_C=3\r\n"
    pairs, bad = parse_env_text(text)
    assert pairs == [("CHASM_A", "1"), ("CHASM_C", "3")]
    assert bad == []


def test_lone_carriage_returns_are_line_breaks() -> None:
    assert parse_env_text("CHASM_A=1\rCHASM_B=2")[0] == [("CHASM_A", "1"), ("CHASM_B", "2")]


@pytest.mark.parametrize(
    "line",
    [
        "just words",
        "=novalue",
        "1BAD=x",
        "BAD NAME=x",
        'CHASM_A="never closed',
        "CHASM_A='never closed",
        'CHASM_A="x" trailing junk',
        "CHASM_A: x",
    ],
)
def test_malformed_lines_are_reported_by_number(line: str) -> None:
    pairs, bad = parse_env_text(f"CHASM_OK=1\n{line}\nCHASM_ALSO=2\n")
    assert pairs == [("CHASM_OK", "1"), ("CHASM_ALSO", "2")]
    assert bad == [2]


# ---- applying ---------------------------------------------------------------------------


def test_file_fills_in_missing_values_and_returns_names_only(tmp_path: Path) -> None:
    path = write(tmp_path, f"CHASM_RUNPOD_S3_SECRET_KEY = {CANARY}\nCHASM_RUNPOD_VOLUME_ID=vol1\n")
    env: dict[str, str] = {}
    result = load_env_file(path, env=env)
    assert env == {"CHASM_RUNPOD_S3_SECRET_KEY": CANARY, "CHASM_RUNPOD_VOLUME_ID": "vol1"}
    assert result.path == path
    assert result.names == ("CHASM_RUNPOD_S3_SECRET_KEY", "CHASM_RUNPOD_VOLUME_ID")
    assert CANARY not in repr(result)


def test_real_environment_wins(tmp_path: Path) -> None:
    path = write(tmp_path, "CHASM_RUNPOD_VOLUME_ID=from-file\nCHASM_RUNPOD_DATACENTER=EU-RO-1\n")
    env = {"CHASM_RUNPOD_VOLUME_ID": "from-shell"}
    result = load_env_file(path, env=env)
    assert env["CHASM_RUNPOD_VOLUME_ID"] == "from-shell"
    assert env["CHASM_RUNPOD_DATACENTER"] == "EU-RO-1"
    assert result.shadowed == ("CHASM_RUNPOD_VOLUME_ID",)
    assert result.names == ("CHASM_RUNPOD_DATACENTER",)


def test_an_empty_real_variable_does_not_block_the_file(tmp_path: Path) -> None:
    path = write(tmp_path, "CHASM_RUNPOD_VOLUME_ID=from-file\n")
    env = {"CHASM_RUNPOD_VOLUME_ID": ""}
    load_env_file(path, env=env)
    assert env["CHASM_RUNPOD_VOLUME_ID"] == "from-file"


def test_override_flag_lets_the_file_win(tmp_path: Path) -> None:
    path = write(tmp_path, "CHASM_RUNPOD_VOLUME_ID=from-file\n")
    env = {"CHASM_RUNPOD_VOLUME_ID": "from-shell"}
    load_env_file(path, override=True, env=env)
    assert env["CHASM_RUNPOD_VOLUME_ID"] == "from-file"


def test_empty_template_lines_set_nothing(tmp_path: Path) -> None:
    """A copied `.env.example` (all values blank) must not blank out or invent anything."""
    path = write(tmp_path, "RUNPOD_API_KEY=\nCHASM_RUNPOD_S3_SECRET_KEY=\n")
    env = {"RUNPOD_API_KEY": "from-shell"}
    result = load_env_file(path, env=env)
    assert env == {"RUNPOD_API_KEY": "from-shell"}
    assert result.names == ()


def test_the_last_line_for_a_name_wins(tmp_path: Path) -> None:
    path = write(tmp_path, "CHASM_X=1\nCHASM_X=2\n")
    env: dict[str, str] = {}
    load_env_file(path, env=env)
    assert env == {"CHASM_X": "2"}


# ---- the allowlist ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "allowed"),
    [
        ("CHASM_RUNPOD_VOLUME_ID", True),
        ("CHASM_GPU_TYPES", True),
        ("RUNPOD_API_KEY", True),
        ("GITHUB_TOKEN", True),
        ("HF_TOKEN", True),
        ("PATH", False),
        ("PYTHONPATH", False),
        ("LD_PRELOAD", False),
        ("HOME", False),
        ("AWS_SECRET_ACCESS_KEY", False),
        ("chasm_lower", False),
        ("MYCHASM_X", False),
        ("CHASM_HOME", False),  # decides where the audit log lives: real environment only
        ("CHASM_ENV_FILE", False),
    ],
)
def test_allowlist(name: str, allowed: bool) -> None:
    assert is_allowed(name) is allowed


def test_disallowed_names_never_reach_the_environment(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "PATH=/evil\nPYTHONPATH=/evil\nLD_PRELOAD=/evil.so\nCHASM_HOME=/elsewhere\n"
        "CHASM_ENV_FILE=/other\nCHASM_RUNPOD_VOLUME_ID=vol1\n",
    )
    env = {"PATH": "/usr/bin"}
    result = load_env_file(path, env=env)
    assert env == {"PATH": "/usr/bin", "CHASM_RUNPOD_VOLUME_ID": "vol1"}
    assert set(result.ignored) == {
        "PATH",
        "PYTHONPATH",
        "LD_PRELOAD",
        "CHASM_HOME",
        "CHASM_ENV_FILE",
    }


# ---- where the file comes from ----------------------------------------------------------


def test_default_path_is_dot_env_in_the_current_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write(tmp_path, "CHASM_X=1\n")
    assert settings.env_file_path({}) == tmp_path / ".env"
    env: dict[str, str] = {}
    result = load_env_file(env=env)  # no CHASM_ENV_FILE in this env mapping
    assert env == {"CHASM_X": "1"}
    assert result.path == tmp_path / ".env"


def test_chasm_env_file_selects_another_file(tmp_path: Path) -> None:
    other = write(tmp_path, "CHASM_X=other\n", name="other.env")
    env = {"CHASM_ENV_FILE": str(other)}
    load_env_file(env=env)
    assert env["CHASM_X"] == "other"


def test_empty_chasm_env_file_disables_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write(tmp_path, "CHASM_X=1\n")
    env = {"CHASM_ENV_FILE": ""}
    result = load_env_file(env=env)
    assert result == EnvLoad(path=None)
    assert "CHASM_X" not in env


def test_missing_file_is_not_an_error(tmp_path: Path) -> None:
    env: dict[str, str] = {}
    assert load_env_file(tmp_path / "nope.env", env=env) == EnvLoad(path=None)
    assert env == {}


def test_a_directory_is_not_a_file(tmp_path: Path) -> None:
    folder = tmp_path / ".env"
    folder.mkdir()
    assert load_env_file(folder, env={}) == EnvLoad(path=None)


# ---- it never leaks ---------------------------------------------------------------------


def test_logging_names_lines_and_never_values(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = write(
        tmp_path,
        f"CHASM_RUNPOD_S3_SECRET_KEY = {CANARY}\nthis line has {CANARY} but is junk\n"
        f'PATH={CANARY}\nCHASM_Q="{CANARY}\n',
    )
    with caplog.at_level(logging.DEBUG, logger="chasm.settings"):
        result = load_env_file(path, env={})
    assert result.bad_lines == (2, 4)
    text = caplog.text
    assert "line 2" in text and "line 4" in text
    assert "PATH" in text  # names are fine
    assert CANARY not in text
    assert CANARY not in repr(result)


def test_the_loader_returns_no_values(tmp_path: Path) -> None:
    result = load_env_file(write(tmp_path, f"CHASM_RUNPOD_S3_SECRET_KEY={CANARY}\n"), env={})
    assert all(CANARY not in str(v) for v in vars(result).values())


def test_unreadable_bytes_do_not_crash(tmp_path: Path) -> None:
    path = write(tmp_path, b"CHASM_A=ok\n\xff\xfe\x00junk=1\nCHASM_B=2\n")
    env: dict[str, str] = {}
    load_env_file(path, env=env)
    assert env["CHASM_A"] == "ok" and env["CHASM_B"] == "2"
