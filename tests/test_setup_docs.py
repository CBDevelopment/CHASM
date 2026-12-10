"""The docs, the agent skill and `.env.example` all agree with the step list."""

import re
from pathlib import Path

from chasm import settings
from chasm.secrets import SECRET_ENV_NAMES
from chasm.setup import render_docs
from chasm.setup.steps import STEP_IDS

ROOT = Path(__file__).resolve().parents[1]


def test_committed_human_docs_match_the_step_list() -> None:
    committed = (ROOT / "docs" / "runpod-setup.md").read_text(encoding="utf-8")
    assert committed == render_docs.render(), (
        "docs/runpod-setup.md is stale: run `uv run python -m chasm.setup.render_docs`"
    )


def test_render_docs_check_mode_agrees() -> None:
    assert render_docs.main(["--check"]) == 0


def test_every_step_is_in_the_human_docs() -> None:
    text = (ROOT / "docs" / "runpod-setup.md").read_text(encoding="utf-8")
    for step_id in STEP_IDS:
        assert f"`{step_id}`" in text
    assert "chasm job cancel" in text and "CHASM_GPU_DISABLE=1" in text and "--max-hours" in text


def test_agent_skill_has_a_runpod_setup_section_naming_every_step() -> None:
    skill = (ROOT / "skills" / "chasm" / "SKILL.md").read_text(encoding="utf-8")
    match = re.search(r"^## Runpod setup\n(.*?)(?=^## |\Z)", skill, re.S | re.M)
    assert match, "skills/chasm/SKILL.md needs a '## Runpod setup' section"
    section = match.group(1)
    for step_id in STEP_IDS:
        assert f"`{step_id}`" in section
    lowered = section.lower()
    assert "chasm runpod setup --json" in section
    assert "never ask the user to paste a secret" in lowered
    assert ".env" in section and "config.toml" in section
    assert "requires: human" in section
    assert "--dry-run" in section and "confirm" in lowered


def test_readme_points_at_the_docs_and_the_command() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/runpod-setup.md" in readme and "chasm runpod setup" in readme
    runpod_docs = (ROOT / "docs/runpod-setup.md").read_text(encoding="utf-8")
    assert "CHASM_RUNPOD_VOLUME_ID" in runpod_docs  # the env var table lives there


# ---- .env.example ---------------------------------------------------------------------------


def example_pairs() -> list[tuple[str, str]]:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    uncommented = "\n".join(
        re.sub(r"^#\s*(?=[A-Z_]+=)", "", line) for line in text.splitlines()
    )  # include the commented-out optional settings
    return settings.parse_env_text(uncommented)[0]


def test_env_example_parses_and_has_no_bad_lines() -> None:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert settings.parse_env_text(text)[1] == []


def test_env_example_secrets_are_empty() -> None:
    values = dict(example_pairs())
    for name in SECRET_ENV_NAMES:
        assert name in values, f"{name} missing from .env.example"
        assert values[name] == "", f"{name} must not have a value in .env.example"


def test_env_example_names_are_all_loadable_and_read_by_the_code() -> None:
    source = "\n".join(
        p.read_text(encoding="utf-8") for p in (ROOT / "src" / "chasm").rglob("*.py")
    )
    for name, _ in example_pairs():
        assert settings.is_allowed(name), f"{name} would be ignored by the .env loader"
        assert f'"{name}"' in source, f"nothing in chasm reads {name}"


def test_env_example_lists_every_setting_setup_checks() -> None:
    names = {n for n, _ in example_pairs()}
    assert {
        "RUNPOD_API_KEY",
        "CHASM_RUNPOD_S3_ACCESS_KEY",
        "CHASM_RUNPOD_S3_SECRET_KEY",
        "CHASM_RUNPOD_VOLUME_ID",
        "CHASM_RUNPOD_DATACENTER",
        "CHASM_GPU_TYPES",
        "CHASM_GPU_MAX_HOURS",
    } <= names


# ---- the secret-writing rule is stated everywhere ---------------------------------------------

RULE = "Secrets are written ONLY by `chasm runpod setup`, ONLY into `./.env`"


def test_the_secret_writing_rule_is_stated_in_every_place_that_mentions_secrets() -> None:
    for relative in (
        "docs/runpod-setup.md",
        "skills/chasm/SKILL.md",
        ".claude/skills/chasm-cli/SKILL.md",
    ):
        text = " ".join((ROOT / relative).read_text(encoding="utf-8").split())
        assert RULE in text, f"{relative} must state the secret-writing rule"
        assert "ONLY after a validated hidden prompt" in text or "hidden input" in text


def test_the_old_never_writes_rule_is_gone() -> None:
    for relative in ("README.md", ".env.example", "src/chasm/settings.py"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "never writes" not in text and "never write secrets" not in text, relative


def test_the_agent_manual_tells_agents_not_to_run_the_wizard() -> None:
    skill = (ROOT / "skills" / "chasm" / "SKILL.md").read_text(encoding="utf-8")
    assert "agents must not run it that way" in skill
    assert "--no-input" in skill and "interactive" in skill


def test_every_step_describes_what_the_wizard_does() -> None:
    from chasm.setup.steps import STEPS

    text = (ROOT / "docs" / "runpod-setup.md").read_text(encoding="utf-8")
    for step in STEPS:
        assert step.interactive, f"{step.id} needs an `interactive` description"
        assert f"In the wizard: {step.interactive}" in text
    assert "The setup wizard" in text and "Windows file permissions are weaker" in text
