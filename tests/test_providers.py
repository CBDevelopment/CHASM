"""The provider registry, `--provider`, bare-group help and the old command names."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from chasm.cli import app
from chasm.commands import job as job_cmd
from chasm.compute import ComputeError, providers

runner = CliRunner()
ROOT = Path(__file__).resolve().parent.parent


def test_default_provider_is_runpod(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHASM_PROVIDER", raising=False)
    assert providers.resolve_name(None) == "runpod"


def test_env_selects_the_provider_and_the_flag_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHASM_PROVIDER", "slurm")
    assert providers.resolve_name(None) == "slurm"
    assert providers.resolve_name("runpod") == "runpod"


def test_unknown_provider_lists_the_registered_ones() -> None:
    with pytest.raises(providers.UnknownProviderError, match="runpod"):
        providers.resolve_name("nope")


def test_slurm_is_not_implemented_yet() -> None:
    with pytest.raises(ComputeError, match="not implemented yet"):
        providers.get_backend("slurm")


def test_registered_lists_only_working_providers() -> None:
    assert providers.registered() == ["runpod"]


@pytest.mark.parametrize("verb", ["list", "status x", "logs x", "download x", "wait x"])
def test_unknown_provider_exits_2_on_every_job_command(verb: str) -> None:
    result = runner.invoke(app, ["job", *verb.split(), "--provider", "nope"])
    assert result.exit_code == 2
    assert "runpod" in result.output


def test_unknown_provider_from_env_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHASM_PROVIDER", "nope")
    assert runner.invoke(app, ["job", "list"]).exit_code == 2


def test_slurm_exits_1_with_a_clear_message() -> None:
    result = runner.invoke(app, ["job", "list", "--provider", "slurm"])
    assert result.exit_code == 1
    assert "not implemented yet" in result.output


def test_submit_and_sam_remote_take_provider() -> None:
    sub = runner.invoke(app, ["job", "submit", "-g", "x", "--provider", "nope", "--", "ls"])
    assert sub.exit_code == 2
    sam = runner.invoke(
        app,
        ["sam", "process-swpc", str(ROOT), "--remote", "--year", "2017", "--max-hours", "1",
         "--provider", "nope", "-g", "x"],
    )  # fmt: skip
    assert sam.exit_code == 2


def test_job_code_never_imports_runpod_modules() -> None:
    text = Path(job_cmd.__file__).read_text(encoding="utf-8")
    assert "compute.runpod" not in text


@pytest.mark.parametrize("args", [[], ["job"], ["runpod"], ["runpod", "volume"]])
def test_bare_groups_print_help_and_exit_0(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 0
    assert "Usage" in result.stdout


def test_old_group_names_are_gone() -> None:
    for group in ("gpu", "setup"):
        assert runner.invoke(app, [group]).exit_code == 2


def test_no_user_facing_text_names_the_old_commands() -> None:
    roots = [
        ROOT / "README.md",
        ROOT / "docs",
        ROOT / "skills",
        ROOT / "src",
        ROOT / ".env.example",
    ]
    roots.append(ROOT / ".claude" / "skills" / "chasm-cli" / "SKILL.md")
    files: list[Path] = []
    for root in roots:
        files += [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
    bad = []
    for path in files:
        if path.suffix not in {".py", ".md", ".txt", ".example", ""} or "__pycache__" in path.parts:
            continue
        if "static" in path.parts or "node_modules" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "chasm gpu " in text or "chasm setup " in text:
            bad.append(str(path.relative_to(ROOT)))
    assert not bad, f"old command names still mentioned in: {bad}"
