"""Contract tests over the live command tree.

These encode the CLI conventions as tests that are *parametrised over every registered
command*, so a new command is covered automatically and cannot skip a rule by being forgotten:

* every `--help` works and is free of terminal escapes when piped;
* a bare invocation of the root and of each group is a help request (stdout, exit 0);
* an unknown subcommand is a usage error (exit 2) that leaves stdout empty;
* errors go to stderr and leave stdout clean (so `cmd > out` and `cmd 2>/dev/null` behave);
* the documented verb vocabulary is consistent (`list`, `download`), with old names kept only as
  hidden aliases.

The tests drive the CLI black-box through `CliRunner`; the network is faked with `respx` or a
fake backend, never touched.
"""

import re
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import respx
import typer.main
from rich.console import Console
from typer.testing import CliRunner

from chasm import sam, zenodo
from chasm.cli import app
from chasm.commands import job as job_cmd
from chasm.commands import runpod as runpod_cmd
from chasm.commands import sam as sam_cmd
from chasm.compute import ComputeError, JobState, JobStatus, VolumeRef

runner = CliRunner()
ESC = "\x1b"
Path_ = tuple[str, ...]


# ---- the tree walker: the one place that knows how to enumerate commands --------------------


def _walk(group: Any, path: Path_ = (), hidden: bool = False) -> Iterator[tuple[Path_, Any, bool]]:
    """Yield (path, command, hidden) for every command below `group`, depth first.

    `hidden` is True for a hidden command and for everything below a hidden group.
    """
    for name, command in sorted(group.commands.items()):
        is_hidden = hidden or bool(getattr(command, "hidden", False))
        yield (*path, name), command, is_hidden
        if hasattr(command, "commands"):
            yield from _walk(command, (*path, name), is_hidden)


_ROOT: Any = typer.main.get_command(app)
_TREE = list(_walk(_ROOT))
DOCUMENTED = [(p, c) for p, c, hidden in _TREE if not hidden]
ALIASES = [p for p, _c, hidden in _TREE if hidden]
GROUPS: list[Path_] = [(), *(p for p, c in DOCUMENTED if hasattr(c, "commands"))]
LEAVES: list[Path_] = [p for p, c in DOCUMENTED if not hasattr(c, "commands")]
HELPABLE: list[Path_] = [(), *(p for p, _c in DOCUMENTED)]


def _id(path: Path_) -> str:
    return " ".join(path) or "chasm"


def _ids(paths: list[Path_]) -> list[str]:
    return [_id(p) for p in paths]


def _help_names(help_text: str) -> set[str]:
    """Command names listed in the Commands panel of a rich help screen."""
    return set(re.findall(r"^[|│]\s+([\w-]+)\s{2,}", help_text, flags=re.MULTILINE))


# ---- the walker must not pass vacuously -------------------------------------------------------


def test_tree_walker_finds_the_known_surface() -> None:
    documented = {p for p, _c in DOCUMENTED}
    assert {
        ("sam", "list"),
        ("sam", "download"),
        ("sam", "process-swpc"),
        ("zenodo", "list"),
        ("zenodo", "download"),
        ("runpod", "gpus"),
        ("job", "submit"),
        ("job", "list"),
        ("job", "status"),
        ("job", "logs"),
        ("job", "download"),
        ("job", "cancel"),
    } <= documented
    assert len(LEAVES) >= 12
    assert {("sam",), ("zenodo",), ("job",), ("runpod",)} <= set(GROUPS)


# ---- help ---------------------------------------------------------------------------------


@pytest.mark.parametrize("path", HELPABLE, ids=_ids(HELPABLE))
def test_help_works_and_is_clean_when_piped(path: Path_) -> None:
    result = runner.invoke(app, [*path, "--help"])
    assert result.exit_code == 0, result.stderr
    assert "Usage" in result.stdout
    assert ESC not in result.stdout
    assert result.stderr == ""


def test_short_help_flag_works_on_the_root() -> None:
    result = runner.invoke(app, ["-h"])
    assert result.exit_code == 0
    assert "Usage" in result.stdout
    assert result.stderr == ""


# ---- bare invocation is a help request ------------------------------------------------------


@pytest.mark.parametrize("path", GROUPS, ids=_ids(GROUPS))
def test_bare_group_prints_help_to_stdout_and_exits_zero(path: Path_) -> None:
    result = runner.invoke(app, list(path))
    assert result.exit_code == 0, result.stderr
    assert "Usage" in result.stdout
    assert result.stderr == ""


@pytest.mark.parametrize("path", GROUPS, ids=_ids(GROUPS))
def test_bare_group_lists_the_commands_it_contains(path: Path_) -> None:
    result = runner.invoke(app, list(path))
    expected = {
        p[len(path)] for p, _c in DOCUMENTED if p[: len(path)] == path and len(p) > len(path)
    }
    assert expected <= _help_names(result.stdout)


@pytest.mark.parametrize("path", GROUPS, ids=_ids(GROUPS))
def test_unknown_subcommand_is_a_usage_error_with_clean_stdout(path: Path_) -> None:
    result = runner.invoke(app, [*path, "bogus-command"])
    assert result.exit_code == 2
    assert result.stdout == ""
    assert result.stderr != ""


# ---- errors go to stderr, stdout stays clean -------------------------------------------------


class FakeBackend:
    """A `ComputeBackend` stand-in: every method raises `error` if one is set."""

    def __init__(self) -> None:
        self.error: ComputeError | None = None
        self.job_status: JobStatus | None = None
        self.jobs: list[JobStatus] = []
        self.pulled: list[tuple[str, Path]] = []
        self.launched: list[object] = []
        self.config = SimpleNamespace(
            datacenter="EU-RO-1", volume_ref=lambda: VolumeRef("vol123", "EU-RO-1")
        )

    def _maybe_raise(self) -> None:
        if self.error:
            raise self.error

    def gpu_offers(self, **_kwargs: Any) -> list[Any]:
        return []  # prices unknown: submit warns and carries on

    def launch(self, spec: object, *, queue: bool = False) -> tuple[str, Any]:
        self.launched.append(spec)
        return "job-1", SimpleNamespace(id="pod-1", cost=0.5)

    def list_jobs(self) -> list[JobStatus]:
        self._maybe_raise()
        return list(self.jobs)

    def status(self, job_id: str) -> JobStatus:
        self._maybe_raise()
        assert self.job_status is not None
        return self.job_status

    def logs(self, job_id: str, *, tail: int | None = None) -> str:
        self._maybe_raise()
        return ""

    def cancel(self, job_id: str) -> None:
        self._maybe_raise()

    def pull(self, job_id: str, dest: Path, *, on_progress: Any = None) -> list[Path]:
        self._maybe_raise()
        self.pulled.append((job_id, dest))
        return []


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    fake = FakeBackend()
    monkeypatch.setattr(job_cmd, "get_backend", lambda provider=None: fake)
    monkeypatch.setattr(job_cmd, "console", Console(width=300))
    monkeypatch.setattr(runpod_cmd, "console", Console(width=300))
    monkeypatch.delenv("CHASM_GPU_TYPES", raising=False)
    return fake


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as mock:
        yield mock


Case = Callable[
    [pytest.MonkeyPatch, Path, FakeBackend, respx.MockRouter], tuple[list[str], int, str]
]


def _sam_download_unknown(
    mp: pytest.MonkeyPatch, tmp: Path, fake: FakeBackend, router: respx.MockRouter
) -> tuple[list[str], int, str]:
    mp.setattr(sam_cmd, "_load_catalog", lambda client: list(sam.FALLBACK_CHECKPOINTS))
    return ["sam", "download", "nope", "-o", str(tmp / "out")], 1, "Unknown checkpoint"


def _sam_process_without_checkpoint(
    mp: pytest.MonkeyPatch, tmp: Path, fake: FakeBackend, router: respx.MockRouter
) -> tuple[list[str], int, str]:
    drawings = tmp / "drawings"
    drawings.mkdir()
    argv = ["sam", "process-swpc", str(drawings), "--checkpoint-dir", str(tmp / "none")]
    return argv, 1, "chasm sam download"


def _zenodo_record_not_found(
    mp: pytest.MonkeyPatch, tmp: Path, fake: FakeBackend, router: respx.MockRouter
) -> tuple[list[str], int, str]:
    router.get(f"{zenodo.API_BASE}/records/123").respond(status_code=404)
    return ["zenodo", "list", "-r", "123"], 1, "not found"


def _gpu_status_unknown_job(
    mp: pytest.MonkeyPatch, tmp: Path, fake: FakeBackend, router: respx.MockRouter
) -> tuple[list[str], int, str]:
    fake.job_status = JobStatus("x", JobState.UNKNOWN, detail="no such job")
    return ["job", "status", "x"], 2, "no such job"


def _gpu_status_failure(
    mp: pytest.MonkeyPatch, tmp: Path, fake: FakeBackend, router: respx.MockRouter
) -> tuple[list[str], int, str]:
    fake.error = ComputeError("Runpod is unreachable")
    return ["job", "status", "x"], 1, "Runpod is unreachable"


def _gpu_list_failure(
    mp: pytest.MonkeyPatch, tmp: Path, fake: FakeBackend, router: respx.MockRouter
) -> tuple[list[str], int, str]:
    fake.error = ComputeError("bad api key")
    return ["job", "list"], 1, "bad api key"


def _gpu_logs_failure(
    mp: pytest.MonkeyPatch, tmp: Path, fake: FakeBackend, router: respx.MockRouter
) -> tuple[list[str], int, str]:
    fake.error = ComputeError("Can't read logs without S3 keys")
    return ["job", "logs", "x"], 1, "S3 keys"


def _gpu_cancel_no_pod(
    mp: pytest.MonkeyPatch, tmp: Path, fake: FakeBackend, router: respx.MockRouter
) -> tuple[list[str], int, str]:
    fake.error = ComputeError("No running pod for x")
    return ["job", "cancel", "x", "--yes"], 1, "No running pod"


def _gpu_download_failure(
    mp: pytest.MonkeyPatch, tmp: Path, fake: FakeBackend, router: respx.MockRouter
) -> tuple[list[str], int, str]:
    fake.error = ComputeError("volume unreachable")
    return ["job", "download", "x", "-o", str(tmp)], 1, "volume unreachable"


def _gpu_submit_without_gpu(
    mp: pytest.MonkeyPatch, tmp: Path, fake: FakeBackend, router: respx.MockRouter
) -> tuple[list[str], int, str]:
    return ["job", "submit", "--", "python", "train.py"], 1, "Choose a GPU"


def _gpu_submit_without_install(
    mp: pytest.MonkeyPatch, tmp: Path, fake: FakeBackend, router: respx.MockRouter
) -> tuple[list[str], int, str]:
    return ["job", "submit", "-g", "NVIDIA A40", "--", "chasm", "sam", "list"], 1, "--install"


ERROR_CASES: dict[str, Case] = {
    "sam download unknown": _sam_download_unknown,
    "sam process-swpc without checkpoint": _sam_process_without_checkpoint,
    "zenodo list record not found": _zenodo_record_not_found,
    "job status unknown job": _gpu_status_unknown_job,
    "job status backend failure": _gpu_status_failure,
    "job list backend failure": _gpu_list_failure,
    "job logs backend failure": _gpu_logs_failure,
    "job cancel with no pod": _gpu_cancel_no_pod,
    "job download failure": _gpu_download_failure,
    "job submit without gpu": _gpu_submit_without_gpu,
    "job submit without install": _gpu_submit_without_install,
}


@pytest.mark.parametrize("case", ERROR_CASES.values(), ids=ERROR_CASES.keys())
def test_errors_go_to_stderr_and_leave_stdout_clean(
    case: Case,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: FakeBackend,
    router: respx.MockRouter,
) -> None:
    argv, expected_exit, needle = case(monkeypatch, tmp_path, backend, router)

    result = runner.invoke(app, argv)

    assert result.exit_code == expected_exit, (result.stdout, result.stderr)
    assert result.stdout == "" or result.stdout.strip() == "", result.stdout
    assert needle in result.stderr, result.stderr
    assert ESC not in result.stderr


def test_submit_without_a_terminal_or_yes_fails_fast_and_launches_nothing(
    backend: FakeBackend,
) -> None:
    """No TTY (CliRunner has none) and no --yes: say how to fix it instead of hanging."""
    argv = ["job", "submit", "-g", "NVIDIA A40", "--no-install", "--", "python", "train.py"]
    result = runner.invoke(app, argv)
    assert result.exit_code == 1
    assert "pass --yes" in result.stderr
    assert "Launch this job?" not in result.stdout + result.stderr  # never prompted
    assert backend.launched == []


# ---- verb vocabulary ----------------------------------------------------------------------


def test_documented_commands_use_one_vocabulary() -> None:
    banned = {"ls", "pull", "fetch", "info"}
    used = {p[-1] for p, _c in DOCUMENTED}
    assert not used & banned, f"synonym verbs on the documented surface: {used & banned}"


@pytest.mark.parametrize("group", ["sam", "zenodo", "job"])
def test_groups_share_the_list_and_download_verbs(group: str) -> None:
    names = {p[1] for p, _c in DOCUMENTED if len(p) == 2 and p[0] == group}
    assert {"list", "download"} <= names


def test_old_names_survive_only_as_hidden_aliases() -> None:
    assert {("job", "ls"), ("job", "pull")} <= set(ALIASES)
    assert ("job", "ls") not in {p for p, _c in DOCUMENTED}
    assert ("job", "pull") not in {p for p, _c in DOCUMENTED}


def test_hidden_aliases_are_not_in_the_group_help() -> None:
    names = _help_names(runner.invoke(app, ["job", "--help"]).stdout)
    assert {"list", "download"} <= names
    assert not names & {"ls", "pull"}


def test_ls_alias_still_runs(backend: FakeBackend) -> None:
    result = runner.invoke(app, ["job", "ls"])
    assert result.exit_code == 0, result.stderr
    assert "No jobs found" in result.stdout


def test_pull_alias_still_runs(backend: FakeBackend, tmp_path: Path) -> None:
    result = runner.invoke(app, ["job", "pull", "job-1", "-o", str(tmp_path)])
    assert result.exit_code == 0, result.stderr
    assert backend.pulled == [("job-1", tmp_path)]
