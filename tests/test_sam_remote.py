"""`chasm sam process-swpc --remote`: upload, ship, launch through `job submit`'s path.

A fake backend records the order of events; no pod, no volume, no network.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

pytest.importorskip("boto3")

from chasm import contract
from chasm.cli import app
from chasm.commands import job as job_cmd
from chasm.commands import runpod as runpod_cmd
from chasm.commands import sam as sam_cmd
from chasm.compute import ComputeError, JobSpec, JobState, JobStatus
from chasm.compute import remote_sam as rs
from chasm.compute.runpod import backend as backend_mod
from chasm.compute.runpod.api import GpuOffer, PodInfo
from chasm.compute.runpod.config import RunpodConfig
from chasm.compute.runpod.volume import UploadResult
from tests.test_json_contract import check_fields

runner = CliRunner()
JOB = "20261209-0142-sam-a1b2c3"
OFFERS = [GpuOffer("NVIDIA A40", "A40", 48, 0.59, "LOW", {"EU-RO-1": "HIGH"})]


class FakeBackend:
    def __init__(self, home: Path) -> None:
        self.home = home
        self.config = RunpodConfig(volume_id="vol123", datacenter="EU-RO-1")
        self.events: list[str] = []
        self.audit_at_first_upload: list[str] | None = None
        self.launched: list[JobSpec] = []
        self.shipped: list[str] = []
        self.present: set[str] = set()
        self.upload_error: ComputeError | None = None
        self.state = JobState.SUCCEEDED

    def _audit_phases(self) -> list[str]:
        out: list[str] = []
        for f in sorted((self.home / "state" / "audit").glob("*.jsonl")):
            out += [json.loads(line)["phase"] for line in f.read_text().splitlines()]
        return out

    def gpu_offers(self, **_: Any) -> list[GpuOffer]:
        return list(OFFERS)

    def upload_dir(
        self,
        local_dir: Path,
        prefix: str,
        *,
        include: Callable[[Path], bool] | None = None,
        force: bool = False,
        on_progress: Any = None,
    ) -> UploadResult:
        if self.audit_at_first_upload is None:
            self.audit_at_first_upload = self._audit_phases()
        if self.upload_error:
            raise self.upload_error
        self.events.append(f"upload_dir {prefix}")
        sizes = [p.stat().st_size for p in local_dir.rglob("*") if include is None or include(p)]
        if on_progress:
            on_progress(sum(sizes))
        return UploadResult(uploaded=len(sizes), bytes_uploaded=sum(sizes))

    def object_exists(self, key: str) -> bool:
        return key in self.present

    def upload_file(self, local: Path, key: str, **_: Any) -> str:
        self.events.append(f"upload_file {key}")
        self.shipped.append(key)
        return "uploaded"

    def launch(self, spec: JobSpec, *, queue: bool = False) -> tuple[str, PodInfo]:
        self.events.append("launch")
        self.launched.append(spec)
        return JOB, PodInfo(id="pod1", name=JOB, status="PROVISIONING", cost=0.59)

    def status(self, job_id: str) -> JobStatus:
        return JobStatus(job_id, self.state, exit_code=0 if self.state is JobState.SUCCEEDED else 1)


@pytest.fixture(autouse=True)
def quiet(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for module in (job_cmd, runpod_cmd, sam_cmd):
        monkeypatch.setattr(module, "console", Console(width=300))
    for var in ("CHASM_GPU_TYPES", "CHASM_GPU_MAX_HOURS", "CHASM_GPU_INSTALL"):
        monkeypatch.delenv(var, raising=False)

    def build(project: Path, out_dir: Path, **_: Any) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        wheel = out_dir / "chasm_2026-0.1.0-py3-none-any.whl"
        wheel.write_bytes(b"fake wheel")
        return wheel

    monkeypatch.setattr(rs, "build_wheel", build)
    monkeypatch.setattr(rs, "find_project_root", lambda start=None: tmp_path)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, chasm_home: Path) -> FakeBackend:
    backend = FakeBackend(chasm_home)
    monkeypatch.setattr(backend_mod, "make_backend", lambda: backend)
    return backend


@pytest.fixture
def drawings(tmp_path: Path) -> Path:
    root = tmp_path / "drawings"
    (root / "2017").mkdir(parents=True)
    (root / "2017" / "a.png").write_bytes(b"a" * 100)
    (root / "2017" / "b.jpg").write_bytes(b"b" * 50)
    (root / "2018").mkdir()
    (root / "2018" / "c.png").write_bytes(b"c")
    return root


def remote(drawings: Path, *args: str) -> Any:
    base = ["sam", "process-swpc", str(drawings), "--remote", "--year", "2017"]
    if "--max-hours" not in args:
        base += ["--max-hours", "4"]
    if "-g" not in args:
        base += ["-g", "NVIDIA A40"]
    return runner.invoke(app, [*base, *args])


# ---- argument checks (nothing is built, uploaded or launched) ----------------------------


def test_remote_needs_a_year(fake: FakeBackend, drawings: Path) -> None:
    result = runner.invoke(
        app, ["sam", "process-swpc", str(drawings), "--remote", "--max-hours", "4", "-g", "x"]
    )
    assert result.exit_code == 2 and "--year YYYY" in result.output
    assert fake.events == []


def test_remote_needs_max_hours(fake: FakeBackend, drawings: Path) -> None:
    result = runner.invoke(
        app,
        ["sam", "process-swpc", str(drawings), "--remote", "--year", "2017", "-g", "NVIDIA A40"],
    )
    assert result.exit_code == 2 and "--max-hours" in result.output and "1.5-3 h" in result.output
    assert fake.events == []


def test_remote_max_hours_from_the_environment(
    fake: FakeBackend, drawings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHASM_GPU_MAX_HOURS", "3")
    result = runner.invoke(
        app,
        [
            "sam", "process-swpc", str(drawings), "--remote", "--year", "2017",
            "-g", "NVIDIA A40", "--dry-run",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "up to $1.77 (3 h)" in result.output


def test_remote_needs_a_gpu(fake: FakeBackend, drawings: Path) -> None:
    result = runner.invoke(
        app,
        ["sam", "process-swpc", str(drawings), "--remote", "--year", "2017", "--max-hours", "4"],
    )
    assert result.exit_code == 1 and "Choose a GPU" in result.output


@pytest.mark.parametrize("flag", [["-d", "cpu"], ["--workers", "2"], ["-c", "vit_h"]])
def test_remote_rejects_local_only_flags(
    fake: FakeBackend, drawings: Path, flag: list[str]
) -> None:
    result = remote(drawings, *flag)
    assert result.exit_code == 2 and "local runs" in result.output
    assert fake.events == []


def test_remote_missing_year_folder_lists_years(fake: FakeBackend, drawings: Path) -> None:
    result = runner.invoke(
        app,
        ["sam", "process-swpc", str(drawings), "--remote", "--year", "2020", "--max-hours", "1"],
    )
    assert result.exit_code == 2 and "2017, 2018" in result.output
    assert fake.events == []


# ---- dry run ----------------------------------------------------------------------------


def test_dry_run_shows_everything_and_does_nothing(
    fake: FakeBackend, drawings: Path, chasm_home: Path
) -> None:
    result = remote(drawings, "--dry-run", "--limit", "3")
    assert result.exit_code == 0, result.output
    out = result.output
    assert "2 files, 150" in out and "data/drawings/2017/" in out  # what would be uploaded
    assert "chasm_2026-0.1.0-py3-none-any.whl" in out and "wheels/" in out
    assert "python3 -m chasm.sam.remote --drawings /workspace/data/drawings" in out
    assert "--year 2017" in out and "--limit 3" in out
    assert "up to $2.36 (4 h)" in out  # price x max-hours, worst case
    assert fake.events == [] and fake.launched == [] and fake.audit_at_first_upload is None
    assert fake._audit_phases() == []


def test_dry_run_json_matches_the_remote_contract(fake: FakeBackend, drawings: Path) -> None:
    result = remote(drawings, "--dry-run", "--json", "--model-type", "vit_b")
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    assert doc["command"] == "sam process-swpc"
    check_fields(doc["data"], contract.CONTRACT["sam process-swpc"].variants["--remote"], "remote")
    data = doc["data"]
    assert data["dryRun"] is True and data["launched"] is False and data["jobId"] is None
    assert data["year"] == "2017" and data["modelType"] == "vit_b"
    assert data["uploads"] == {
        "source": str(drawings / "2017"),
        "destination": "data/drawings/2017",
        "files": 2,
        "sizeBytes": 150,
    }
    assert data["wheel"]["status"] == "pending"
    assert data["worstCaseCost"] == pytest.approx(2.36)


# ---- launch -----------------------------------------------------------------------------


def test_launch_uploads_after_the_audit_record_then_launches(
    fake: FakeBackend, drawings: Path, chasm_home: Path
) -> None:
    result = remote(drawings, "--yes")
    assert result.exit_code == 0, result.output
    assert fake.audit_at_first_upload == ["pending"]  # recorded before anything was sent
    assert fake.events[0] == "upload_dir data/drawings/2017"
    assert fake.events[1].startswith("upload_file wheels/")
    assert fake.events[-1] == "launch"
    assert fake._audit_phases() == ["pending", "launched"]
    [spec] = fake.launched
    assert spec.python_version == "3.13" and spec.max_hours == 4 and spec.name == "sam"
    assert spec.install is not None and spec.install.startswith("chasm-2026[remote-sam] @ file:///")
    assert spec.command[:3] == ("python3", "-m", "chasm.sam.remote")
    assert spec.requirements and spec.clean_volume_cache
    assert f"chasm sam import {JOB} --year 2017" in result.output
    assert f"chasm job wait {JOB}" in result.output


def test_unchanged_wheel_is_not_uploaded_again(fake: FakeBackend, drawings: Path) -> None:
    wheel = rs.describe_wheel(_fake_wheel(drawings.parent))
    fake.present.add(wheel.key)
    assert remote(drawings, "--yes").exit_code == 0
    assert fake.shipped == []
    assert "launch" in fake.events


def _fake_wheel(folder: Path) -> Path:
    path = folder / "chasm_2026-0.1.0-py3-none-any.whl"
    path.write_bytes(b"fake wheel")
    return path


def test_limit_and_model_reach_the_pod_command(fake: FakeBackend, drawings: Path) -> None:
    assert remote(drawings, "--yes", "--limit", "3", "--model-type", "vit_b").exit_code == 0
    cmd = fake.launched[0].command
    assert cmd[cmd.index("--model-type") + 1] == "vit_b" and cmd[cmd.index("--limit") + 1] == "3"


def test_json_launch_result(fake: FakeBackend, drawings: Path) -> None:
    result = remote(drawings, "--yes", "--json")
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    check_fields(doc["data"], contract.CONTRACT["sam process-swpc"].variants["--remote"], "remote")
    assert doc["data"]["launched"] is True and doc["data"]["jobId"] == JOB
    assert doc["nextSteps"][:2] == [f"chasm job wait {JOB}", f"chasm sam import {JOB} --year 2017"]


def test_needs_confirmation_without_a_terminal(fake: FakeBackend, drawings: Path) -> None:
    result = remote(drawings)
    assert result.exit_code == 1 and "--yes" in result.output
    assert fake.events == []  # nothing uploaded, nothing launched


@pytest.mark.usefixtures("interactive")
def test_declining_the_prompt_uploads_nothing(fake: FakeBackend, drawings: Path) -> None:
    result = runner.invoke(
        app,
        [
            "sam",
            "process-swpc",
            str(drawings),
            "--remote",
            "--year",
            "2017",
            "--max-hours",
            "4",
            "-g",
            "NVIDIA A40",
        ],
        input="n\n",
    )
    assert result.exit_code == 1 and fake.events == []


def test_killswitch_blocks_before_anything_is_sent(
    fake: FakeBackend, drawings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHASM_GPU_DISABLE", "1")
    result = remote(drawings, "--yes")
    assert result.exit_code == 1 and "disabled" in result.output
    assert fake.events == [] and fake._audit_phases() == []


def test_upload_failure_is_audited_and_nothing_launches(fake: FakeBackend, drawings: Path) -> None:
    fake.upload_error = ComputeError("Runpod S3 rejected the keys")
    result = remote(drawings, "--yes")
    assert result.exit_code == 1 and "rejected the keys" in result.output
    assert fake.launched == []
    assert fake._audit_phases() == ["pending", "failed"]


def test_wait_continues_like_submit_and_points_at_import(fake: FakeBackend, drawings: Path) -> None:
    result = remote(drawings, "--yes", "--wait")
    assert result.exit_code == 0, result.output
    assert f"Next: chasm sam import {JOB} --year 2017" in result.output


def test_wait_failure_exits_one(fake: FakeBackend, drawings: Path) -> None:
    fake.state = JobState.FAILED
    result = remote(drawings, "--yes", "--wait")
    assert result.exit_code == 1


def test_empty_year_is_an_error(fake: FakeBackend, drawings: Path, tmp_path: Path) -> None:
    (drawings / "2019").mkdir()
    result = runner.invoke(
        app,
        [
            "sam",
            "process-swpc",
            str(drawings),
            "--remote",
            "--year",
            "2019",
            "--max-hours",
            "1",
            "-g",
            "NVIDIA A40",
            "--yes",
        ],
    )
    assert result.exit_code == 1 and "No drawing images" in result.output
    assert fake.events == []
