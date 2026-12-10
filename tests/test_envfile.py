"""The `.env` writer: append-only, style-preserving, atomic, and careful with secrets."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from chasm import envfile
from chasm.envfile import EnvWriteError, write_env
from chasm.settings import parse_env_text

CANARY = "rps_CANARYWRITERSECRET0123456789"
ACCESS = "user_CANARYWRITERACCESS0123456789"
HAS_GIT = shutil.which("git") is not None


def read(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def git_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)


# ---- appending ----------------------------------------------------------------------------------


def test_creates_a_missing_file(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    env: dict[str, str] = {}
    result = write_env(target, {"CHASM_RUNPOD_VOLUME_ID": "abc"}, env=env)
    assert read(target) == "CHASM_RUNPOD_VOLUME_ID=abc\n"
    assert result.created and result.added == ("CHASM_RUNPOD_VOLUME_ID",)
    assert env == {"CHASM_RUNPOD_VOLUME_ID": "abc"}  # the loader's view is updated at once


def test_creates_parent_folders(tmp_path: Path) -> None:
    target = tmp_path / "deep" / "dir" / ".env"
    write_env(target, {"CHASM_GPU_MAX_HOURS": "4"}, env={})
    assert read(target) == "CHASM_GPU_MAX_HOURS=4\n"


def test_appends_only_missing_keys_and_never_reorders(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    original = "# mine\nZ_OTHER=1\nCHASM_GPU_MAX_HOURS=2\n\nCHASM_RUNPOD_DATACENTER=EU-RO-1"
    target.write_text(original, encoding="utf-8", newline="")
    result = write_env(
        target,
        {"CHASM_GPU_MAX_HOURS": "2", "CHASM_RUNPOD_VOLUME_ID": "v1", "CHASM_GPU_TYPES": "A,B"},
        env={},
    )
    assert read(target) == original + "\nCHASM_RUNPOD_VOLUME_ID=v1\nCHASM_GPU_TYPES=A,B\n"
    assert result.unchanged == ("CHASM_GPU_MAX_HOURS",)
    assert not result.created


def test_crlf_files_stay_crlf(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    target.write_bytes(b"CHASM_RUNPOD_DATACENTER=EU-RO-1\r\n# end\r\n")
    write_env(target, {"CHASM_RUNPOD_VOLUME_ID": "v1", "CHASM_GPU_MAX_HOURS": "4"}, env={})
    raw = target.read_bytes()
    assert raw == (
        b"CHASM_RUNPOD_DATACENTER=EU-RO-1\r\n# end\r\nCHASM_RUNPOD_VOLUME_ID=v1\r\n"
        b"CHASM_GPU_MAX_HOURS=4\r\n"
    )
    assert b"\n" not in raw.replace(b"\r\n", b"")


def test_crlf_file_without_final_newline(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    target.write_bytes(b"A_X=1\r\nCHASM_RUNPOD_DATACENTER=EU-RO-1")
    write_env(target, {"CHASM_GPU_MAX_HOURS": "4"}, env={})
    assert target.read_bytes().endswith(b"EU-RO-1\r\nCHASM_GPU_MAX_HOURS=4\r\n")


def test_spacing_style_of_the_file_is_kept(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    target.write_text("CHASM_RUNPOD_DATACENTER = EU-RO-1\n", encoding="utf-8", newline="")
    write_env(target, {"CHASM_RUNPOD_VOLUME_ID": "v1"}, env={})
    assert read(target) == "CHASM_RUNPOD_DATACENTER = EU-RO-1\nCHASM_RUNPOD_VOLUME_ID = v1\n"


def test_default_spacing_has_no_spaces(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    target.write_text("# only a comment\n", encoding="utf-8", newline="")
    write_env(target, {"CHASM_GPU_MAX_HOURS": "4"}, env={})
    assert read(target) == "# only a comment\nCHASM_GPU_MAX_HOURS=4\n"


def test_awkward_values_round_trip_through_the_loader(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    values = {
        "CHASM_GPU_TYPES": "NVIDIA A40,NVIDIA RTX A5000",
        "CHASM_RUNPOD_IMAGE": 'a "quoted" #hash \\ slash',
    }
    write_env(target, values, env={})
    assert dict(parse_env_text(read(target))[0]) == values


@pytest.mark.parametrize("bad", ["line\nbreak", "tab\x00nul", "cr\rreturn"])
def test_control_characters_are_refused_and_nothing_is_written(tmp_path: Path, bad: str) -> None:
    target = tmp_path / ".env"
    with pytest.raises(EnvWriteError) as info:
        write_env(target, {"CHASM_GPU_TYPES": bad}, env={})
    assert bad not in str(info.value) and not target.exists()


def test_names_the_loader_would_ignore_are_refused(tmp_path: Path) -> None:
    for name in ("PATH", "CHASM_HOME", "CHASM_ENV_FILE", "LD_PRELOAD"):
        with pytest.raises(EnvWriteError):
            write_env(tmp_path / ".env", {name: "x"}, env={})
    assert not (tmp_path / ".env").exists()


# ---- existing keys ------------------------------------------------------------------------------


def test_an_existing_different_value_is_not_replaced_silently(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    target.write_text("CHASM_GPU_MAX_HOURS=2\n", encoding="utf-8", newline="")
    env: dict[str, str] = {}
    result = write_env(target, {"CHASM_GPU_MAX_HOURS": "9"}, env=env)
    assert read(target) == "CHASM_GPU_MAX_HOURS=2\n"
    assert result.kept == ("CHASM_GPU_MAX_HOURS",) and result.written == ()
    assert env == {}  # the kept value is the file's, not ours


def test_replace_rewrites_exactly_one_line(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    target.write_bytes(b"A_X=1\r\nexport CHASM_GPU_MAX_HOURS = 2\r\nB_Y=2\r\n")
    result = write_env(
        target, {"CHASM_GPU_MAX_HOURS": "9"}, replace={"CHASM_GPU_MAX_HOURS"}, env={}
    )
    assert target.read_bytes() == b"A_X=1\r\nexport CHASM_GPU_MAX_HOURS = 9\r\nB_Y=2\r\n"
    assert result.replaced == ("CHASM_GPU_MAX_HOURS",)


def test_an_empty_template_line_is_filled_in_place(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    target.write_text(
        "# top\nCHASM_GPU_MAX_HOURS=\nCHASM_GPU_TYPES=x\n", encoding="utf-8", newline=""
    )
    result = write_env(target, {"CHASM_GPU_MAX_HOURS": "4"}, env={})
    assert read(target) == "# top\nCHASM_GPU_MAX_HOURS=4\nCHASM_GPU_TYPES=x\n"
    assert result.added == ("CHASM_GPU_MAX_HOURS",)


def test_rerun_is_idempotent(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    values = {"CHASM_RUNPOD_VOLUME_ID": "v1", "CHASM_GPU_MAX_HOURS": "4"}
    write_env(target, values, env={})
    first = target.read_bytes()
    again = write_env(target, values, env={})
    assert target.read_bytes() == first
    assert again.written == () and set(again.unchanged) == set(values)


# ---- atomicity and permissions ------------------------------------------------------------------


def test_a_failed_write_leaves_the_original_and_no_part_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / ".env"
    target.write_text("A_X=1\n", encoding="utf-8", newline="")

    def boom(src: object, dst: object) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(EnvWriteError):
        write_env(target, {"CHASM_GPU_MAX_HOURS": "4"}, env={})
    assert read(target) == "A_X=1\n"
    assert not (tmp_path / ".env.part").exists()


def test_the_write_goes_through_a_part_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / ".env"
    seen: list[tuple[str, str]] = []
    real = os.replace

    def spy(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        seen.append((Path(src).name, Path(dst).name))
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    write_env(target, {"CHASM_GPU_MAX_HOURS": "4"}, env={})
    assert seen == [(".env.part", ".env")]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes only")
def test_a_new_file_is_owner_only(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    write_env(target, {"CHASM_GPU_MAX_HOURS": "4"}, env={})
    assert target.stat().st_mode & 0o777 == 0o600


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes only")
def test_an_existing_files_mode_is_kept(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    target.write_text("A_X=1\n", encoding="utf-8", newline="")
    target.chmod(0o640)
    write_env(target, {"CHASM_GPU_MAX_HOURS": "4"}, env={})
    assert target.stat().st_mode & 0o777 == 0o640


# ---- secrets and git ----------------------------------------------------------------------------


def test_a_secret_is_registered_for_redaction_and_applied(tmp_path: Path) -> None:
    from chasm.secrets import redact

    env: dict[str, str] = {}
    write_env(tmp_path / ".env", {"CHASM_RUNPOD_S3_SECRET_KEY": CANARY}, env=env)
    assert env["CHASM_RUNPOD_S3_SECRET_KEY"] == CANARY
    assert CANARY not in redact(f"oops {CANARY}")


def test_no_git_gives_a_warning_but_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(envfile, "git_ignore_state", lambda path: "no_git")
    result = write_env(tmp_path / ".env", {"RUNPOD_API_KEY": CANARY}, env={})
    assert result.warnings and CANARY not in " ".join(result.warnings)
    assert CANARY in read(tmp_path / ".env")


def test_non_secrets_never_consult_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(path: Path) -> str:
        raise AssertionError("git was consulted")

    monkeypatch.setattr(envfile, "git_ignore_state", boom)
    write_env(tmp_path / ".env", {"CHASM_GPU_MAX_HOURS": "4"}, env={})


@pytest.mark.skipif(not HAS_GIT, reason="git not installed")
class TestGit:
    def test_secret_refused_when_not_ignored(self, tmp_path: Path) -> None:
        git_repo(tmp_path)
        target = tmp_path / ".env"
        with pytest.raises(EnvWriteError) as info:
            write_env(target, {"RUNPOD_API_KEY": CANARY}, env={})
        assert CANARY not in str(info.value) and "git-ignored" in str(info.value)
        assert not target.exists()

    def test_secret_allowed_when_ignored(self, tmp_path: Path) -> None:
        git_repo(tmp_path)
        (tmp_path / ".gitignore").write_text(".env\n", encoding="utf-8", newline="")
        result = write_env(tmp_path / ".env", {"RUNPOD_API_KEY": CANARY}, env={})
        assert result.added == ("RUNPOD_API_KEY",) and not result.warnings

    def test_non_secret_allowed_when_not_ignored(self, tmp_path: Path) -> None:
        git_repo(tmp_path)
        write_env(tmp_path / ".env", {"CHASM_GPU_MAX_HOURS": "4"}, env={})
        assert (tmp_path / ".env").exists()

    def test_state_reports_each_case(self, tmp_path: Path) -> None:
        assert envfile.git_ignore_state(tmp_path / ".env") == "no_git"
        git_repo(tmp_path)
        assert envfile.git_ignore_state(tmp_path / ".env") == "not_ignored"
        (tmp_path / ".gitignore").write_text(".env\n", encoding="utf-8", newline="")
        assert envfile.git_ignore_state(tmp_path / ".env") == "ignored"

    def test_add_to_gitignore_makes_it_ignored(self, tmp_path: Path) -> None:
        git_repo(tmp_path)
        (tmp_path / ".gitignore").write_bytes(b"build/")  # no trailing newline, LF default
        envfile.add_to_gitignore(tmp_path / ".env")
        assert read(tmp_path / ".gitignore") == "build/\n/.env\n"
        assert envfile.git_ignore_state(tmp_path / ".env") == "ignored"

    def test_add_to_gitignore_outside_a_repo_fails(self, tmp_path: Path) -> None:
        with pytest.raises(EnvWriteError):
            envfile.add_to_gitignore(tmp_path / ".env")
