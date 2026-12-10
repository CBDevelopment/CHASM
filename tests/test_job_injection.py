"""Untrusted-text and default-view regressions for `job`, `runpod` and `sam process-swpc`.

Everything a pod, the Runpod API or the volume sends back is attacker-controlled text. These
tests feed hostile strings (rich markup that crashes or restyles output, and terminal escapes
that clear the screen or ring the bell) through every command that prints remote text, and
assert the commands neither crash nor pass the bytes through. They also pin the "default view
answers the question asked" behaviours (`runpod gpus`, `--dry-run`) and closed-vocabulary
validation (`--cloud`).
"""

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from chasm.cli import app
from chasm.commands import job as job_cmd
from chasm.commands import runpod as runpod_cmd
from chasm.commands import sam as sam_cmd
from chasm.compute import ComputeError, JobState, JobStatus, VolumeRef
from chasm.compute.runpod.api import GpuOffer

runner = CliRunner()

MARKUP = "[/oops] [bold red]PWNED[/bold red]"
HOSTILE = f"boom {MARKUP} \x1b[2J\x1b[31m\x07 end"
DC = "EU-RO-1"
STARTED = datetime(2026, 12, 9, 1, 43, tzinfo=UTC)


def assert_clean(text: str) -> None:
    """No terminal escapes or bell reached the output."""
    assert "\x1b" not in text, repr(text)
    assert "\x07" not in text, repr(text)


def assert_markup_shown_literally(text: str) -> None:
    """The hostile markup is visible as text: it was neither interpreted nor lost."""
    assert "[/oops]" in text, text
    assert "[bold red]PWNED[/bold red]" in text, text


def assert_ran_without_crashing(result: Any) -> None:
    """Typer exits raise SystemExit in the runner; anything else is a crash (e.g. MarkupError)."""
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(
        result.exception
    )


# ---- a minimal fake backend -------------------------------------------------------------


class FakeBackend:
    def __init__(self) -> None:
        self.config = SimpleNamespace(datacenter=DC, volume_ref=lambda: VolumeRef("vol123", DC))
        self.offers: list[GpuOffer] = []
        self.offer_calls: list[dict[str, Any]] = []
        self.launched: list[Any] = []
        self.jobs: list[JobStatus] = []
        self.job_status: JobStatus | None = None
        self.log_text = ""
        self.error: ComputeError | None = None

    def _maybe_raise(self) -> None:
        if self.error:
            raise self.error

    def gpu_offers(
        self, *, cloud: str = "SECURE", count: int = 1, availability: bool = True
    ) -> list[GpuOffer]:
        self.offer_calls.append({"cloud": cloud, "count": count, "availability": availability})
        self._maybe_raise()
        return list(self.offers)

    def launch(self, spec: Any, *, queue: bool = False) -> tuple[str, Any]:
        self.launched.append(spec)
        return "job-1", SimpleNamespace(id="pod-1", cost=0.59)

    def list_jobs(self) -> list[JobStatus]:
        self._maybe_raise()
        return list(self.jobs)

    def status(self, job_id: str) -> JobStatus:
        self._maybe_raise()
        assert self.job_status is not None
        return self.job_status

    def logs(self, job_id: str, *, tail: int | None = None) -> str:
        self._maybe_raise()
        return self.log_text

    def cancel(self, job_id: str) -> None:
        self._maybe_raise()


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    fake = FakeBackend()
    monkeypatch.setattr(job_cmd, "get_backend", lambda provider=None: fake)
    monkeypatch.setattr(job_cmd, "console", Console(width=300))  # no wrapping of long cells
    monkeypatch.setattr(runpod_cmd, "console", Console(width=300))
    monkeypatch.delenv("CHASM_GPU_TYPES", raising=False)
    monkeypatch.delenv("CHASM_GPU_MAX_HOURS", raising=False)
    return fake


# ---- hostile text through every command that prints remote text -------------------------


def test_list_survives_hostile_job_text(backend: FakeBackend) -> None:
    backend.jobs = [
        JobStatus(
            f"20260101-0000-x-aaaaaa {HOSTILE}",
            JobState.FAILED,
            started_at=STARTED,
            detail=HOSTILE,
        )
    ]
    result = runner.invoke(app, ["job", "list"])
    assert_ran_without_crashing(result)
    assert result.exit_code == 0, result.stderr
    assert_clean(result.stdout + result.stderr)
    assert_markup_shown_literally(result.stdout)


@pytest.mark.parametrize(
    ("state", "exit_code"),
    [
        (JobState.PENDING, 0),
        (JobState.RUNNING, 0),
        (JobState.SUCCEEDED, 0),
        (JobState.FAILED, 1),
        (JobState.CANCELLED, 1),
    ],
)
def test_status_survives_hostile_text_in_every_state(
    backend: FakeBackend, state: JobState, exit_code: int
) -> None:
    backend.job_status = JobStatus(
        "job-1", state, started_at=STARTED, machine_id=HOSTILE, hourly_cost=0.59, detail=HOSTILE
    )
    result = runner.invoke(app, ["job", "status", "job-1"])
    assert_ran_without_crashing(result)
    assert result.exit_code == exit_code, (result.stdout, result.stderr)
    assert_clean(result.stdout + result.stderr)
    assert_markup_shown_literally(result.stdout)


def test_status_of_an_unknown_job_exits_two_with_the_reason_on_stderr(
    backend: FakeBackend,
) -> None:
    backend.job_status = JobStatus("job-1", JobState.UNKNOWN, detail=f"no such job {HOSTILE}")
    result = runner.invoke(app, ["job", "status", "job-1"])
    assert_ran_without_crashing(result)
    assert result.exit_code == 2
    assert result.stdout == ""
    assert_clean(result.stderr)
    assert_markup_shown_literally(result.stderr)


def test_logs_strip_terminal_escapes_and_do_not_interpret_markup(backend: FakeBackend) -> None:
    backend.log_text = f"first line\n{HOSTILE}\n\tindented last line\n"
    result = runner.invoke(app, ["job", "logs", "job-1"])
    assert_ran_without_crashing(result)
    assert result.exit_code == 0, result.stderr
    assert_clean(result.stdout + result.stderr)
    assert_markup_shown_literally(result.stdout)
    lines = result.stdout.splitlines()
    assert "first line" in lines[0]  # multi-line structure is preserved
    assert any("indented last line" in line for line in lines)


def test_logs_empty_message_is_styled_not_literal_markup(backend: FakeBackend) -> None:
    backend.log_text = ""
    result = runner.invoke(app, ["job", "logs", "job-1"])
    assert result.exit_code == 0, result.stderr
    assert "log is empty so far" in result.stdout
    assert "[dim]" not in result.stdout
    assert "[/dim]" not in result.stdout


@pytest.mark.parametrize(
    "argv",
    [
        ["job", "list"],
        ["job", "status", "job-1"],
        ["job", "logs", "job-1"],
        ["job", "cancel", "job-1", "--yes"],
        ["runpod", "gpus"],
    ],
    ids=lambda argv: argv[1],
)
def test_hostile_error_message_from_the_api_is_safe_on_stderr(
    backend: FakeBackend, argv: list[str]
) -> None:
    backend.error = ComputeError(f"Runpod said: {HOSTILE}")
    result = runner.invoke(app, argv)
    assert_ran_without_crashing(result)
    assert result.exit_code == 1
    assert result.stdout == ""
    assert_clean(result.stderr)
    assert_markup_shown_literally(result.stderr)


def test_types_survives_hostile_catalog_values(backend: FakeBackend) -> None:
    backend.offers = [
        GpuOffer(
            f"NVIDIA {HOSTILE}",
            "Hostile",
            24,
            0.5,
            f"LOW{HOSTILE}",
            {DC: f"LOW\x07{MARKUP}"},
        )
    ]
    result = runner.invoke(app, ["runpod", "gpus"])
    assert_ran_without_crashing(result)
    assert result.exit_code == 0, result.stderr
    assert_clean(result.stdout + result.stderr)
    assert_markup_shown_literally(result.stdout)


# ---- `runpod gpus`: the default view answers "what can I rent here, cheaply?" ---------------

GOOD = GpuOffer("NVIDIA A40", "A40", 48, 0.59, "LOW", {DC: "HIGH", "CA-MTL-1": "LOW"})
FREE = GpuOffer("NVIDIA Free", "Free", 8, 0.0, "LOW", {DC: "LOW"})  # price 0.00
GONE = GpuOffer("NVIDIA Gone", "Gone", 24, 0.5, "NONE", {DC: "NONE"})  # out of stock
PLACEHOLDER = GpuOffer("unknown", "unknown", 0, 0.3, "LOW", {DC: "LOW"})  # placeholder id
ELSEWHERE = GpuOffer("NVIDIA Elsewhere", "Else", 24, 0.4, "LOW", {"US-IL-1": "LOW"})  # not here
NOT_RENTABLE = (FREE, GONE, PLACEHOLDER, ELSEWHERE)


def test_types_default_view_hides_what_cannot_be_rented_here(backend: FakeBackend) -> None:
    backend.offers = [FREE, GONE, PLACEHOLDER, ELSEWHERE, GOOD]
    result = runner.invoke(app, ["runpod", "gpus"])
    assert result.exit_code == 0, result.stderr
    assert "NVIDIA A40" in result.stdout
    for offer in NOT_RENTABLE:
        assert offer.id not in result.stdout, f"{offer.id} should be hidden by default"
    assert DC in result.stdout  # says which region the list is for


def test_types_all_shows_the_whole_catalog(backend: FakeBackend) -> None:
    backend.offers = [FREE, GONE, PLACEHOLDER, ELSEWHERE, GOOD]
    result = runner.invoke(app, ["runpod", "gpus", "--all"])
    assert result.exit_code == 0, result.stderr
    for offer in (GOOD, *NOT_RENTABLE):
        assert offer.id in result.stdout, f"{offer.id} should be listed with --all"


def test_types_with_nothing_rentable_says_so_on_stderr_and_points_at_all(
    backend: FakeBackend,
) -> None:
    backend.offers = [GONE, ELSEWHERE]
    result = runner.invoke(app, ["runpod", "gpus"])
    assert result.exit_code == 0
    assert result.stdout == ""
    assert "--all" in result.stderr
    assert DC in result.stderr


def test_types_asks_the_catalog_for_the_requested_cloud(backend: FakeBackend) -> None:
    backend.offers = [GOOD]
    result = runner.invoke(app, ["runpod", "gpus", "--cloud", "community"])
    assert result.exit_code == 0, result.stderr
    assert backend.offer_calls[-1]["cloud"] == "COMMUNITY"


# ---- `--cloud` is a closed vocabulary ---------------------------------------------------


def test_submit_rejects_an_unknown_cloud_as_a_usage_error(backend: FakeBackend) -> None:
    argv = ["job", "submit", "-g", "NVIDIA A40", "--cloud", "foo", "--no-install", "--yes"]
    result = runner.invoke(app, [*argv, "--", "python", "train.py"])
    assert result.exit_code == 2
    assert result.stdout == ""
    assert "--cloud" in result.stderr
    assert backend.launched == []


def test_types_rejects_an_unknown_cloud_as_a_usage_error(backend: FakeBackend) -> None:
    result = runner.invoke(app, ["runpod", "gpus", "--cloud", "foo"])
    assert result.exit_code == 2
    assert result.stdout == ""
    assert "--cloud" in result.stderr
    assert backend.offer_calls == []  # nothing was sent to the API


@pytest.mark.parametrize(("flag", "expected"), [("community", "COMMUNITY"), ("SECURE", "SECURE")])
def test_submit_accepts_the_cloud_in_any_case(
    backend: FakeBackend, flag: str, expected: str
) -> None:
    backend.offers = [GOOD]
    argv = ["job", "submit", "-g", "NVIDIA A40", "--cloud", flag, "--no-install", "--dry-run"]
    result = runner.invoke(app, [*argv, "--", "python", "train.py"])
    assert result.exit_code == 0, result.stderr
    assert expected in result.stdout
    assert backend.offer_calls[-1]["cloud"] == expected


# ---- `job submit --dry-run` -------------------------------------------------------------


def test_submit_dry_run_shows_the_plan_without_prompting_or_launching(
    backend: FakeBackend,
) -> None:
    backend.offers = [GOOD]
    argv = ["job", "submit", "-g", "NVIDIA A40", "--max-hours", "12", "--no-install", "--dry-run"]
    result = runner.invoke(app, [*argv, "--", "python", "train.py"])
    assert result.exit_code == 0, result.stderr
    assert "$0.59/hr" in result.stdout
    assert "$7.08" in result.stdout  # worst case = price x max hours
    assert "Launch this job?" not in result.stdout + result.stderr  # no prompt
    assert backend.launched == []


def test_submit_warns_about_a_missing_time_cap_on_stderr_not_stdout(backend: FakeBackend) -> None:
    backend.offers = [GOOD]
    argv = ["job", "submit", "-g", "NVIDIA A40", "--no-install", "--dry-run"]
    result = runner.invoke(app, [*argv, "--", "python", "train.py"])
    assert result.exit_code == 0, result.stderr
    assert "No --max-hours" in result.stderr
    assert "No --max-hours" not in result.stdout


def test_submit_price_lookup_failure_still_shows_the_plan(backend: FakeBackend) -> None:
    backend.error = ComputeError("catalog down")
    argv = ["job", "submit", "-g", "NVIDIA A40", "--no-install", "--dry-run"]
    result = runner.invoke(app, [*argv, "--", "python", "train.py"])
    assert result.exit_code == 0, result.stderr
    assert "catalog down" in result.stderr  # the warning is diagnostics: stderr
    assert "unknown" in result.stdout  # price shown as unknown
    assert backend.launched == []


# ---- `sam process-swpc --dry-run`: relative paths, capped preview ----------------------


@pytest.fixture
def sam_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Arguments for a dry run over a drawings tree; the heavy ML modules are never used."""
    pytest.importorskip("cv2")
    pytest.importorskip("torch")
    monkeypatch.setattr(sam_cmd, "console", Console(width=300))
    ckpts = tmp_path / "checkpoints"
    ckpts.mkdir()
    (ckpts / "sam_vit_b_01ec64.pth").write_bytes(b"not a real checkpoint")
    drawings = tmp_path / "drawings"
    out = tmp_path / "processed"

    def make(n_2017: int, n_2018: int) -> list[str]:
        for year, count in (("2017", n_2017), ("2018", n_2018)):
            (drawings / year).mkdir(parents=True, exist_ok=True)
            for i in range(count):
                (drawings / year / f"d{i:02d}.png").write_bytes(b"")  # find_images checks suffixes
        return [
            "sam",
            "process-swpc",
            str(drawings),
            "-o",
            str(out),
            "--checkpoint-dir",
            str(ckpts),
            "-d",
            "cpu",
            "--dry-run",
        ]

    return SimpleNamespace(make=make, root=tmp_path, out=out)


def _rows(output: str) -> list[str]:
    """The preview rows: indented `src -> dest` lines (the unindented header also has ` -> `)."""
    lines = output.replace("\\", "/").splitlines()
    return [line for line in lines if line.startswith("  ") and " -> " in line]


def test_sam_dry_run_prints_paths_relative_to_the_input_and_output_dirs(sam_dry_run: Any) -> None:
    result = runner.invoke(app, sam_dry_run.make(2, 1))
    assert result.exit_code == 0, result.stderr
    rows = _rows(result.stdout)
    assert [row.strip() for row in rows] == [
        "2017/d00.png -> 2017/d00-SAM_masks.npz",
        "2017/d01.png -> 2017/d01-SAM_masks.npz",
        "2018/d00.png -> 2018/d00-SAM_masks.npz",
    ]
    for row in rows:  # the long absolute prefix is not repeated on every row
        assert str(sam_dry_run.root).replace("\\", "/") not in row
    assert "more" not in result.stdout  # under the cap: nothing elided
    assert not sam_dry_run.out.exists()  # a dry run writes nothing


def test_sam_dry_run_caps_the_preview_and_says_how_many_were_left_out(sam_dry_run: Any) -> None:
    cap = sam_cmd.DRY_RUN_ROWS
    result = runner.invoke(app, sam_dry_run.make(cap + 5, 1))  # cap + 6 images in total
    assert result.exit_code == 0, result.stderr
    assert len(_rows(result.stdout)) == cap
    assert "... and 6 more" in result.stdout
    assert not sam_dry_run.out.exists()
