"""Unit tests for the shared terminal helpers in `chasm.ui`.

Regression cover for the audit findings about stdout/stderr hygiene (F1), untrusted remote
text (F4), non-blocking prompts (F7) and bare invocation (F2).
"""

import io
from types import SimpleNamespace
from typing import Any

import pytest
import typer
from rich.console import Console
from rich.errors import MarkupError
from typer.testing import CliRunner

from chasm import ui

runner = CliRunner()


def render(markup_text: str) -> str:
    """What a user would see if `markup_text` were printed through rich."""
    buf = io.StringIO()
    Console(file=buf, width=200, force_terminal=False, color_system=None).print(markup_text)
    return buf.getvalue()


# ---- strip_control ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("\x1b[31mred\x1b[0m", "red"),  # CSI colour
        ("\x1b[2Jcleared", "cleared"),  # CSI clear screen
        ("\x1b[1;38;5;196mbold\x1b[m", "bold"),  # CSI with parameters
        ("\x1b]0;window title\x07text", "text"),  # OSC terminated by BEL
        ("\x1b]8;;http://evil\x1b\\link\x1b]8;;\x1b\\", "link"),  # OSC 8 hyperlink, ST terminator
        ("ding\x07dong", "dingdong"),  # bell
        ("a\x00b\x01c\x08d", "abcd"),  # C0 controls
        ("a\x0bb\x0cc", "abc"),  # vertical tab, form feed
        ("over\rwrite", "overwrite"),  # carriage return can overwrite a line
        ("a\x7fb", "ab"),  # DEL
        ("a\x9bb", "ab"),  # 8-bit CSI (C1)
        ("a\x85b", "ab"),  # C1 NEL
    ],
)
def test_strip_control_removes_terminal_sequences(raw: str, clean: str) -> None:
    assert ui.strip_control(raw) == clean


def test_strip_control_keeps_newline_tab_and_unicode() -> None:
    text = "line one\n\tindented\nnaïve ✓ 日本語"
    assert ui.strip_control(text) == text


def test_strip_control_leaves_no_escape_byte_behind() -> None:
    hostile = "\x1b[2J\x1b[31m\x07\x1b]0;t\x07\x1b(B\x1bc end"
    cleaned = ui.strip_control(hostile)
    assert "\x1b" not in cleaned
    assert "\x07" not in cleaned
    assert cleaned.endswith("end")


# ---- safe_text --------------------------------------------------------------------------


def test_safe_text_prints_markup_literally() -> None:
    text = "boom [/oops] [bold red]PWNED[/bold red]"
    assert render(ui.safe_text(text)).strip() == text


def test_unescaped_markup_is_the_bug_safe_text_prevents() -> None:
    """Documents why safe_text exists: raw remote text crashes or restyles rich output."""
    with pytest.raises(MarkupError):
        render("detail [/oops]")
    assert "PWNED" in render("[bold red]PWNED[/bold red]")
    assert "[bold red]" not in render("[bold red]PWNED[/bold red]")  # markup was consumed


def test_safe_text_strips_escapes_and_escapes_markup_together() -> None:
    shown = render(ui.safe_text("\x1b[2J[/oops]\x07 ok"))
    assert "\x1b" not in shown
    assert "\x07" not in shown
    assert "[/oops] ok" in shown


def test_safe_text_leaves_plain_text_alone() -> None:
    assert ui.safe_text("pod abc123 is RUNNING") == "pod abc123 is RUNNING"


# ---- fail / error / warn ----------------------------------------------------------------


def test_fail_writes_to_stderr_not_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    exit_ = ui.fail("something broke")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "something broke" in captured.err
    assert isinstance(exit_, typer.Exit)
    assert exit_.exit_code == 1


def test_fail_uses_the_given_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    assert ui.fail("no such job", 2).exit_code == 2
    assert "no such job" in capsys.readouterr().err


def test_fail_returns_the_exit_instead_of_raising(capsys: pytest.CaptureFixture[str]) -> None:
    """`raise ui.fail(...)` is the calling convention: fail itself must not raise."""
    result = ui.fail("x")
    assert isinstance(result, typer.Exit)
    capsys.readouterr()


def test_fail_escapes_remote_text(capsys: pytest.CaptureFixture[str]) -> None:
    ui.fail("api said [/oops] [bold]x[/bold] \x1b[2J\x07")
    err = capsys.readouterr().err
    assert "[/oops]" in err
    assert "[bold]x[/bold]" in err
    assert "\x1b" not in err
    assert "\x07" not in err


def test_error_prints_to_stderr_and_does_not_exit(capsys: pytest.CaptureFixture[str]) -> None:
    ui.error("one of many failed")  # returns normally: the caller decides whether to exit
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "one of many failed" in captured.err


def test_warn_writes_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    ui.warn("careful [/x]")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "careful [/x]" in captured.err


# ---- is_interactive ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stdin_tty", "stdout_tty", "expected"),
    [(True, True, True), (True, False, False), (False, True, False), (False, False, False)],
)
def test_is_interactive_needs_both_stdin_and_stdout_on_a_terminal(
    monkeypatch: pytest.MonkeyPatch, stdin_tty: bool, stdout_tty: bool, expected: bool
) -> None:
    monkeypatch.setattr("chasm.ui.sys.stdin", SimpleNamespace(isatty=lambda: stdin_tty))
    monkeypatch.setattr("chasm.ui.sys.stdout", SimpleNamespace(isatty=lambda: stdout_tty))
    assert ui.is_interactive() is expected


# ---- confirm_or_fail --------------------------------------------------------------------


def _confirm_spy(monkeypatch: pytest.MonkeyPatch, *, answer: bool = True) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_confirm(prompt: str, **kwargs: Any) -> bool:
        calls.append({"prompt": prompt, **kwargs})
        if not answer:
            raise typer.Abort
        return True

    monkeypatch.setattr("chasm.ui.typer.confirm", fake_confirm)
    return calls


def test_confirm_or_fail_with_yes_never_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _confirm_spy(monkeypatch)
    monkeypatch.setattr(ui, "is_interactive", lambda: False)  # even with no terminal
    ui.confirm_or_fail("Launch?", yes=True)
    assert calls == []


def test_confirm_or_fail_without_a_terminal_fails_fast_and_says_how_to_fix(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _confirm_spy(monkeypatch)
    monkeypatch.setattr(ui, "is_interactive", lambda: False)
    with pytest.raises(typer.Exit) as excinfo:
        ui.confirm_or_fail("Launch?", yes=False)
    assert excinfo.value.exit_code == 1
    assert calls == []  # never blocks waiting for input that cannot come
    captured = capsys.readouterr()
    assert "pass --yes" in captured.err
    assert captured.out == ""


def test_confirm_or_fail_on_a_terminal_asks_and_aborts_on_no(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _confirm_spy(monkeypatch)
    monkeypatch.setattr(ui, "is_interactive", lambda: True)
    ui.confirm_or_fail("Launch this job?", yes=False)
    assert calls == [{"prompt": "Launch this job?", "abort": True}]

    _confirm_spy(monkeypatch, answer=False)
    with pytest.raises(typer.Abort):
        ui.confirm_or_fail("Launch this job?", yes=False)


# ---- help_when_bare ---------------------------------------------------------------------


def _group_app() -> typer.Typer:
    group = typer.Typer(help="A test group.")

    @group.callback(invoke_without_command=True)
    def _callback(ctx: typer.Context) -> None:
        ui.help_when_bare(ctx)

    @group.command()
    def hello() -> None:
        """Say hello."""
        typer.echo("hello")

    return group


def test_help_when_bare_prints_help_to_stdout_and_exits_zero() -> None:
    result = runner.invoke(_group_app(), [])
    assert result.exit_code == 0
    assert "Usage" in result.stdout
    assert "hello" in result.stdout
    assert result.stderr == ""


def test_help_when_bare_does_not_get_in_the_way_of_a_subcommand() -> None:
    result = runner.invoke(_group_app(), ["hello"])
    assert result.exit_code == 0
    assert result.stdout.strip() == "hello"
    assert "Usage" not in result.stdout


def test_unknown_subcommand_is_still_a_usage_error() -> None:
    result = runner.invoke(_group_app(), ["bogus"])
    assert result.exit_code == 2
    assert result.stdout == ""


# ---- human_size -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, "0 B"),
        (1, "1 B"),
        (999, "999 B"),
        (1000, "1.0 KB"),
        (1500, "1.5 KB"),
        (5_000_000, "5.0 MB"),
        (375_042_383, "375.0 MB"),
        (2_500_000_000, "2.5 GB"),
        (1000**4, "1.0 TB"),
    ],
)
def test_human_size(n: int, expected: str) -> None:
    assert ui.human_size(n) == expected
