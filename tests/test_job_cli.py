"""CLI tests for `chasm job` with a fake backend patched in at `make_backend`.

No network and no Runpod: the fake records what the commands ask of it.
"""

import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

pytest.importorskip("boto3")  # the real backend module imports the S3 reader

from chasm.cli import app
from chasm.commands import job as job_cmd
from chasm.compute import ComputeError, JobSpec, JobState, JobStatus
from chasm.compute.runpod import backend as backend_mod
from chasm.compute.runpod.api import GpuOffer, PodInfo
from chasm.compute.runpod.config import RunpodConfig

runner = CliRunner()
JOB = "20261209-0142-sam-a1b2c3"
CONFIG = RunpodConfig(volume_id="vol123", datacenter="EU-RO-1")
STARTED = datetime(2026, 12, 9, 1, 43, tzinfo=UTC)

OFFERS = [
    GpuOffer("NVIDIA A40", "A40", 48, 0.59, "LOW", {"EU-RO-1": "HIGH", "CA-MTL-1": "LOW"}),
    GpuOffer("NVIDIA RTX 4090", "RTX 4090", 24, 0.69, "MEDIUM", {"US-IL-1": "MEDIUM"}),
    GpuOffer("NVIDIA T4", "T4", 16, 0.2, "HIGH", {"EU-RO-1": "HIGH"}),
    GpuOffer("NVIDIA NoPrice", "NoPrice", 80, None, "LOW", {}),
]


class FakeBackend:
    name = "runpod"

    def __init__(self) -> None:
        self.config = CONFIG
        self.offers = list(OFFERS)
        self.offers_error: ComputeError | None = None
        self.offer_calls: list[dict[str, Any]] = []
        self.launched: list[JobSpec] = []
        self.launch_error: ComputeError | None = None
        self.jobs: list[JobStatus] = []
        self.statuses: dict[str, JobStatus] = {}
        self.status_error: ComputeError | None = None
        self.log_text = ""
        self.log_tails: list[int | None] = []
        self.cancelled: list[str] = []
        self.cancel_error: ComputeError | None = None
        self.pull_error: ComputeError | None = None
        self.pulled: list[tuple[str, Path]] = []

    def gpu_offers(
        self, *, cloud: str = "SECURE", count: int = 1, availability: bool = True
    ) -> list[GpuOffer]:
        self.offer_calls.append({"cloud": cloud, "count": count, "availability": availability})
        if self.offers_error:
            raise self.offers_error
        return list(self.offers)

    def launch(self, spec: JobSpec, *, queue: bool = False) -> tuple[str, PodInfo]:
        if self.launch_error:
            raise self.launch_error
        self.launched.append(spec)
        return JOB, PodInfo(id="pod1", name=JOB, status="PROVISIONING", cost=0.59)

    def list_jobs(self) -> list[JobStatus]:
        return list(self.jobs)

    def status(self, job_id: str) -> JobStatus:
        if self.status_error:
            raise self.status_error
        return self.statuses[job_id]

    def logs(self, job_id: str, *, tail: int | None = None) -> str:
        self.log_tails.append(tail)
        return self.log_text

    def cancel(self, job_id: str) -> None:
        if self.cancel_error:
            raise self.cancel_error
        self.cancelled.append(job_id)

    def pull(self, job_id: str, dest: Path, *, on_progress: Any = None) -> list[Path]:
        if self.pull_error:
            raise self.pull_error
        self.pulled.append((job_id, dest))
        if on_progress:
            on_progress(100)
            on_progress(23)
        return [dest / job_id / "status.json", dest / job_id / "outputs" / "a.npz"]


@pytest.fixture(autouse=True)
def wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop rich wrapping so output assertions are stable."""
    monkeypatch.setattr(job_cmd, "console", Console(width=300))
    for var in ("CHASM_GPU_TYPES", "CHASM_GPU_MAX_HOURS", "CHASM_GPU_INSTALL"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    backend = FakeBackend()
    monkeypatch.setattr(backend_mod, "make_backend", lambda: backend)
    return backend


def submit(*args: str, remote: tuple[str, ...] = ("python", "train.py"), **kwargs: Any) -> Any:
    return runner.invoke(app, ["job", "submit", *args, "--", *remote], **kwargs)


# ---- submit: validation -----------------------------------------------------------------


def test_submit_without_gpu_fails(fake: FakeBackend) -> None:
    result = submit("--yes")
    assert result.exit_code == 1
    assert "Choose a GPU" in result.output
    assert "CHASM_GPU_TYPES" in result.output
    assert fake.launched == []


def test_submit_gpu_types_from_env_comma_list(
    fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHASM_GPU_TYPES", "NVIDIA A40, NVIDIA RTX 4090")
    result = submit("--yes")
    assert result.exit_code == 0, result.output
    assert fake.launched[0].gpu_types == ("NVIDIA A40", "NVIDIA RTX 4090")


def test_submit_gpu_flag_overrides_env_and_repeats(
    fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHASM_GPU_TYPES", "NVIDIA T4")
    result = submit("-g", "NVIDIA A40", "-g", "NVIDIA RTX 4090", "--yes")
    assert result.exit_code == 0, result.output
    assert fake.launched[0].gpu_types == ("NVIDIA A40", "NVIDIA RTX 4090")


def test_submit_chasm_command_needs_install(fake: FakeBackend) -> None:
    result = submit("-g", "NVIDIA A40", "--yes", remote=("chasm", "sam", "list"))
    assert result.exit_code == 1
    assert "won't have chasm" in result.output
    assert fake.launched == []


def test_submit_chasm_command_with_no_install(fake: FakeBackend) -> None:
    result = submit("-g", "NVIDIA A40", "--yes", "--no-install", remote=("chasm", "sam", "list"))
    assert result.exit_code == 0, result.output
    assert fake.launched[0].install is None
    assert fake.launched[0].command == ("chasm", "sam", "list")


def test_submit_chasm_command_with_install_option(fake: FakeBackend) -> None:
    result = submit(
        "-g", "NVIDIA A40", "--yes", "--install", "chasm-2026[ml]", remote=("chasm", "sam", "list")
    )
    assert result.exit_code == 0, result.output
    assert fake.launched[0].install == "chasm-2026[ml]"


def test_submit_install_from_env(fake: FakeBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHASM_GPU_INSTALL", "chasm-2026 @ git+https://x/y.git")
    result = submit("-g", "NVIDIA A40", "--yes", remote=("chasm", "sam", "list"))
    assert result.exit_code == 0, result.output
    assert fake.launched[0].install == "chasm-2026 @ git+https://x/y.git"


def test_submit_non_chasm_command_needs_no_install(fake: FakeBackend) -> None:
    result = submit("-g", "NVIDIA A40", "--yes")
    assert result.exit_code == 0, result.output
    assert fake.launched[0].install is None


def test_submit_env_bad_format(fake: FakeBackend) -> None:
    result = submit("-g", "NVIDIA A40", "--yes", "--env", "NOEQUALS")
    assert result.exit_code == 1
    assert "KEY=VALUE" in result.output
    assert fake.launched == []


def test_submit_env_values_may_contain_equals(fake: FakeBackend) -> None:
    result = submit("-g", "NVIDIA A40", "--yes", "-e", "A=b=c", "-e", "EMPTY=")
    assert result.exit_code == 0, result.output
    assert dict(fake.launched[0].env) == {"A": "b=c", "EMPTY": ""}


def test_submit_pass_env_missing_variable(
    fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GPU_TEST_TOKEN", raising=False)
    result = submit("-g", "NVIDIA A40", "--yes", "--pass-env", "GPU_TEST_TOKEN")
    assert result.exit_code == 1
    assert "GPU_TEST_TOKEN" in result.output
    assert fake.launched == []


def test_submit_pass_env_forwards_value_without_printing_it(
    fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPU_TEST_TOKEN", "s3cr3t-value")
    result = submit("-g", "NVIDIA A40", "--yes", "--pass-env", "GPU_TEST_TOKEN")
    assert result.exit_code == 0, result.output
    assert dict(fake.launched[0].env) == {"GPU_TEST_TOKEN": "s3cr3t-value"}
    assert "s3cr3t-value" not in result.output


def test_submit_builds_spec_from_options(fake: FakeBackend) -> None:
    result = runner.invoke(
        app,
        [
            "job", "submit", "-g", "NVIDIA A40", "-n", "train-unet", "--count", "2",
            "--max-hours", "12", "--cloud", "community", "--disk", "120", "--yes",
            "--", "python", "train.py", "--out", "{output}",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    spec = fake.launched[0]
    assert spec.name == "train-unet"
    assert spec.command == ("python", "train.py", "--out", "{output}")  # backend expands it
    assert spec.gpu_count == 2
    assert spec.max_hours == 12
    assert spec.cloud == "COMMUNITY"
    assert spec.container_disk_gb == 120
    assert spec.volume == CONFIG.volume_ref()


def test_submit_max_hours_from_env(fake: FakeBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHASM_GPU_MAX_HOURS", "6")
    result = submit("-g", "NVIDIA A40", "--yes")
    assert result.exit_code == 0, result.output
    assert fake.launched[0].max_hours == 6


def test_submit_rejects_zero_count(fake: FakeBackend) -> None:
    result = submit("-g", "NVIDIA A40", "--yes", "--count", "0")
    assert result.exit_code == 2
    assert fake.launched == []


# ---- submit: cost preview, confirmation, launch -----------------------------------------


def test_submit_dry_run_shows_price_and_worst_case_and_launches_nothing(
    fake: FakeBackend,
) -> None:
    result = submit("-g", "NVIDIA A40", "--max-hours", "12", "--dry-run")
    assert result.exit_code == 0, result.output
    assert "$0.59/hr" in result.output
    assert "$7.08" in result.output  # 0.59 * 12
    assert "12 h" in result.output
    assert fake.launched == []
    assert fake.offer_calls == [{"cloud": "SECURE", "count": 1, "availability": False}]


def test_submit_price_range_uses_worst_gpu_and_gpu_count(fake: FakeBackend) -> None:
    result = submit(
        "-g", "NVIDIA A40", "-g", "NVIDIA RTX 4090", "--count", "2", "--max-hours", "10",
        "--dry-run",
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "$1.18-$1.38/hr" in result.output  # 2 x (0.59 .. 0.69)
    assert "$13.80" in result.output  # worst: 1.38 * 10


def test_submit_without_max_hours_warns(fake: FakeBackend) -> None:
    result = submit("-g", "NVIDIA A40", "--dry-run")
    assert result.exit_code == 0, result.output
    assert "No --max-hours" in result.output
    assert "no cap set" in result.output


def test_submit_with_max_hours_does_not_warn(fake: FakeBackend) -> None:
    result = submit("-g", "NVIDIA A40", "--max-hours", "3", "--dry-run")
    assert "No --max-hours" not in result.output


def test_submit_declined_confirmation_launches_nothing(
    fake: FakeBackend, interactive: None
) -> None:
    result = submit("-g", "NVIDIA A40", input="n\n")
    assert result.exit_code == 1
    assert "Launch this job?" in result.output
    assert fake.launched == []


def test_submit_confirmed_interactively_launches(fake: FakeBackend, interactive: None) -> None:
    result = submit("-g", "NVIDIA A40", input="y\n")
    assert result.exit_code == 0, result.output
    assert len(fake.launched) == 1


def test_submit_yes_launches_and_prints_follow_up_commands(fake: FakeBackend) -> None:
    result = submit("-g", "NVIDIA A40", "--yes")
    assert result.exit_code == 0, result.output
    assert f"Launched {JOB}" in result.output
    assert "pod1" in result.output
    assert "$0.59/hr" in result.output
    for verb in ("status", "logs", "download", "cancel"):
        assert f"chasm job {verb} {JOB}" in result.output


def test_submit_price_lookup_failure_still_proceeds(fake: FakeBackend) -> None:
    fake.offers_error = ComputeError("catalog down")
    result = submit("-g", "NVIDIA A40", "--max-hours", "4", "--yes")
    assert result.exit_code == 0, result.output
    assert "look up prices" in result.output
    assert "unknown" in result.output
    assert len(fake.launched) == 1


def test_submit_warns_about_gpu_not_in_catalog(fake: FakeBackend) -> None:
    result = submit("-g", "NVIDIA A40", "-g", "NVIDIA Imaginary", "--dry-run")
    assert result.exit_code == 0, result.output
    assert "Not in the GPU catalog" in result.output
    assert "NVIDIA Imaginary" in result.output
    assert "$0.59/hr" in result.output  # priced from the GPUs that are known


def test_submit_launch_error_exits_cleanly(fake: FakeBackend) -> None:
    fake.launch_error = ComputeError("no capacity anywhere")
    result = submit("-g", "NVIDIA A40", "--yes")
    assert result.exit_code == 1
    assert "no capacity anywhere" in result.output
    assert "Traceback" not in result.output


# ---- ls / status ------------------------------------------------------------------------


def test_ls_lists_jobs_with_states(fake: FakeBackend) -> None:
    fake.jobs = [
        JobStatus(JOB, JobState.RUNNING, started_at=STARTED),
        JobStatus("20261208-2359-train-ffffff", JobState.SUCCEEDED, exit_code=0),
        JobStatus("20261207-0101-x-000000", JobState.FAILED, detail="timed out after 12 hours"),
    ]
    result = runner.invoke(app, ["job", "list"])
    assert result.exit_code == 0, result.output
    for text in (JOB, "20261208-2359-train-ffffff", "running", "succeeded", "failed", "timed out"):
        assert text in result.output
    assert "2026-12-09 01:43" in result.output


def test_ls_empty(fake: FakeBackend) -> None:
    result = runner.invoke(app, ["job", "list"])
    assert result.exit_code == 0
    assert "No jobs found" in result.output


STATUS_EXIT = {
    JobState.PENDING: 0,
    JobState.RUNNING: 0,
    JobState.SUCCEEDED: 0,
    JobState.FAILED: 1,
    JobState.CANCELLED: 1,
    JobState.UNKNOWN: 2,
}


@pytest.mark.parametrize("state", list(JobState))
def test_status_renders_every_state(fake: FakeBackend, state: JobState) -> None:
    fake.statuses[JOB] = JobStatus(
        JOB,
        state,
        exit_code=0 if state is JobState.SUCCEEDED else None,
        started_at=STARTED,
        machine_id="pod1",
        hourly_cost=0.59,
        detail="some detail",
    )
    result = runner.invoke(app, ["job", "status", JOB])
    assert result.exit_code == STATUS_EXIT[state], result.output
    if state is JobState.UNKNOWN:  # an unreadable/unknown job is an error: stderr, exit 2
        assert result.stdout == ""
        assert "some detail" in result.stderr
        return
    assert JOB in result.stdout
    assert state.value in result.stdout
    assert "pod: pod1" in result.stdout
    assert "cost/hr: $0.59" in result.stdout
    assert "detail: some detail" in result.stdout
    assert ("chasm job download" in result.stdout) is (state is JobState.SUCCEEDED)


def test_status_prints_zero_exit_code(fake: FakeBackend) -> None:
    fake.statuses[JOB] = JobStatus(JOB, JobState.SUCCEEDED, exit_code=0)
    result = runner.invoke(app, ["job", "status", JOB])
    assert "exit code: 0" in result.output


def test_status_error_exits_cleanly(fake: FakeBackend) -> None:
    fake.status_error = ComputeError("Runpod said no")
    result = runner.invoke(app, ["job", "status", JOB])
    assert result.exit_code == 1
    assert "Runpod said no" in result.output


# ---- logs -------------------------------------------------------------------------------


def test_logs_prints_text_verbatim_and_passes_tail(fake: FakeBackend) -> None:
    fake.log_text = "step 1 [bold]not markup[/bold]\nstep 2"
    result = runner.invoke(app, ["job", "logs", JOB, "--tail", "5"])
    assert result.exit_code == 0, result.output
    assert "[bold]not markup[/bold]" in result.output
    assert "step 2" in result.output
    assert fake.log_tails == [5]


def test_logs_default_tail_is_100(fake: FakeBackend) -> None:
    runner.invoke(app, ["job", "logs", JOB])
    assert fake.log_tails == [100]


def test_logs_empty_fallback_has_no_literal_markup(fake: FakeBackend) -> None:
    result = runner.invoke(app, ["job", "logs", JOB])
    assert result.exit_code == 0
    assert "log is empty so far" in result.output
    assert "[dim]" not in result.output


def test_logs_empty_still_says_so(fake: FakeBackend) -> None:
    result = runner.invoke(app, ["job", "logs", JOB])
    assert result.exit_code == 0
    assert "log is empty so far" in result.output


# ---- pull -------------------------------------------------------------------------------


def test_pull_reports_files_and_bytes(fake: FakeBackend, tmp_path: Path) -> None:
    result = runner.invoke(app, ["job", "download", JOB, "-o", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert fake.pulled == [(JOB, tmp_path)]
    assert "2 file(s)" in result.output
    assert "123 B" in result.output  # 100 + 23 from the progress callback
    assert str((tmp_path / JOB).resolve()) in result.output


def test_pull_default_destination(fake: FakeBackend) -> None:
    result = runner.invoke(app, ["job", "download", JOB])
    assert result.exit_code == 0, result.output
    assert fake.pulled == [(JOB, Path("remote_jobs"))]


def test_pull_error_exits_cleanly(fake: FakeBackend, tmp_path: Path) -> None:
    fake.pull_error = ComputeError("Can't pull artifacts without S3 keys")
    result = runner.invoke(app, ["job", "download", JOB, "-o", str(tmp_path)])
    assert result.exit_code == 1
    assert "S3 keys" in result.output


# ---- cancel -----------------------------------------------------------------------------


def test_cancel_yes_skips_confirmation(fake: FakeBackend) -> None:
    result = runner.invoke(app, ["job", "cancel", JOB, "-y"])
    assert result.exit_code == 0, result.output
    assert fake.cancelled == [JOB]
    assert "Terminated" in result.output


def test_cancel_confirmed(fake: FakeBackend, interactive: None) -> None:
    result = runner.invoke(app, ["job", "cancel", JOB], input="y\n")
    assert result.exit_code == 0, result.output
    assert fake.cancelled == [JOB]


def test_cancel_declined(fake: FakeBackend, interactive: None) -> None:
    result = runner.invoke(app, ["job", "cancel", JOB], input="n\n")
    assert result.exit_code == 1
    assert fake.cancelled == []


def test_cancel_without_pod_exits_cleanly(fake: FakeBackend) -> None:
    fake.cancel_error = ComputeError("No running pod for job; it has finished")
    result = runner.invoke(app, ["job", "cancel", JOB, "-y"])
    assert result.exit_code == 1
    assert "No running pod" in result.output
    assert "Terminated" not in result.output


# ---- types ------------------------------------------------------------------------------


def test_types_table_shows_price_and_volume_datacenter_availability(fake: FakeBackend) -> None:
    result = runner.invoke(app, ["runpod", "gpus"])
    assert result.exit_code == 0, result.output
    assert "in stock in EU-RO-1" in result.output
    assert "in EU-RO-1" in result.output
    lines = {line.split()[2]: line for line in result.output.splitlines() if "NVIDIA" in line}
    assert "0.59" in lines["A40"] and "HIGH" in lines["A40"]
    assert "T4" in lines
    assert "RTX" not in lines  # not stocked in the volume's DC: hidden by default
    assert "NoPrice" not in result.output  # unpriced GPUs are hidden
    assert fake.offer_calls == [{"cloud": "SECURE", "count": 1, "availability": True}]


def test_types_min_vram_filters(fake: FakeBackend) -> None:
    result = runner.invoke(app, ["runpod", "gpus", "--min-vram", "40"])
    assert result.exit_code == 0, result.output
    assert "A40" in result.output
    assert "RTX 4090" not in result.output
    assert "T4" not in result.output


def test_types_uppercases_cloud(fake: FakeBackend) -> None:
    runner.invoke(app, ["runpod", "gpus", "--cloud", "community"])
    assert fake.offer_calls[0]["cloud"] == "COMMUNITY"


def test_types_api_error_exits_cleanly(fake: FakeBackend) -> None:
    fake.offers_error = ComputeError("unauthorised")
    result = runner.invoke(app, ["runpod", "gpus"])
    assert result.exit_code == 1
    assert "unauthorised" in result.output


# ---- configuration problems -------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        ["job", "list"],
        ["runpod", "gpus"],
        ["job", "status", JOB],
        ["job", "logs", JOB],
        ["job", "download", JOB],
        ["job", "cancel", JOB, "-y"],
    ],
)
def test_missing_runpod_config_is_a_clean_error(
    args: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("CHASM_RUNPOD_VOLUME_ID", "CHASM_RUNPOD_DATACENTER"):
        monkeypatch.delenv(var, raising=False)
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "CHASM_RUNPOD_VOLUME_ID" in result.output
    assert "Traceback" not in result.output


def test_submit_missing_runpod_config_is_a_clean_error(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("CHASM_RUNPOD_VOLUME_ID", "CHASM_RUNPOD_DATACENTER"):
        monkeypatch.delenv(var, raising=False)
    result = submit("-g", "NVIDIA A40", "--yes")
    assert result.exit_code == 1
    assert "CHASM_RUNPOD_VOLUME_ID" in result.output


def test_missing_gpu_extra_points_at_uv_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "chasm.compute.runpod.backend", None)
    result = runner.invoke(app, ["job", "list"])
    assert result.exit_code == 1
    assert "uv sync --extra gpu" in result.output


def test_printable_replaces_what_the_console_cannot_encode() -> None:
    """A Windows cp1252 console crashed on pip/uv progress glyphs in `chasm job logs`."""
    from rich.console import Console

    from chasm.ui import printable

    with Path(os.devnull).open("w", encoding="cp1252") as sink:
        con = Console(file=sink)
        assert con.encoding == "cp1252"
        assert printable("ok ━━ done", con) == "ok ?? done"


@pytest.mark.parametrize("sub", ["status", "download", "logs", "wait", "cancel"])
def test_job_commands_reject_a_job_id_with_path_parts(sub: str) -> None:
    result = runner.invoke(app, ["job", sub, "../../elsewhere"])
    assert result.exit_code == 2
