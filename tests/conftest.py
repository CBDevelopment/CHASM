"""Shared fixtures: stable rich output and a switch for 'a person is at the terminal'."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from rich.console import Console

from chasm import ui


@pytest.fixture(autouse=True)
def wide_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop rich wrapping error messages (they go to stderr) so substring asserts are stable."""
    monkeypatch.setattr(ui, "err", Console(stderr=True, width=300))


@pytest.fixture(autouse=True)
def chasm_home(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point CHASM_HOME at a throwaway folder so no test touches the real `~/.chasm`.

    The folder is separate from `tmp_path` (tests assert on what lands in their own dir), and
    the killswitch is cleared so a developer's environment can't leak into a test.
    """
    home = tmp_path_factory.mktemp("chasm-home")
    monkeypatch.setenv("CHASM_HOME", str(home))
    monkeypatch.delenv("CHASM_GPU_DISABLE", raising=False)
    return home


@pytest.fixture(autouse=True)
def no_real_dotenv(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Never read the developer's real `.env` (it holds real secrets) during a test.

    `chasm` reads `./.env` on every run and tests run from the repo folder, so point
    CHASM_ENV_FILE at a file that does not exist. Tests of the reader set it themselves.
    """
    missing = tmp_path_factory.mktemp("no-dotenv") / ".env"
    monkeypatch.setenv("CHASM_ENV_FILE", str(missing))
    return missing


@pytest.fixture(autouse=True)
def no_runpodctl_config(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never pick up the developer's real runpodctl-saved API key (~/.runpod/config.toml)."""
    from chasm.compute.runpod import config

    missing = tmp_path_factory.mktemp("no-runpodctl") / "config.toml"
    monkeypatch.setattr(config, "CLI_CONFIG_PATH", missing)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)


@pytest.fixture
def interactive(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend stdin and stdout are a terminal, so confirmation prompts are shown."""
    monkeypatch.setattr(ui, "is_interactive", lambda: True)


@pytest.fixture(autouse=True)
def restore_settings_environment() -> Iterator[None]:
    """The setup wizard sets settings in `os.environ` for the rest of its run; undo that.

    A test that invokes the wizard in-process must not leak a key or volume id into the next
    test, so snapshot and restore every variable chasm reads from a `.env` file.
    """
    prefixes = ("CHASM_", "RUNPOD_", "GITHUB_TOKEN", "HF_TOKEN")
    before = {k: v for k, v in os.environ.items() if k.startswith(prefixes)}
    yield
    for name in [k for k in os.environ if k.startswith(prefixes)]:
        del os.environ[name]
    os.environ.update(before)


@pytest.fixture(autouse=True)
def _no_real_browser(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """No test may open a page in the developer's real browser.

    `chasm gui` and the Runpod wizard call `webbrowser.open`; a test that forgot `--no-browser`
    once opened an empty `http://localhost:0/` tab on every run. Tests that care about the call
    patch `webbrowser.open` themselves or inject an opener, which overrides this.
    """
    opened: list[str] = []

    def fake_open(url: str, *args: object, **kwargs: object) -> bool:
        opened.append(url)
        return False

    monkeypatch.setattr("webbrowser.open", fake_open)
    return opened
