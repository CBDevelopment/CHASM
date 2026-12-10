"""`chasm train run --remote` and `chasm train import`, with a fake backend: no pod, no volume,
no network. The dry run must not even build a backend."""

import json
import socket
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

pytest.importorskip("boto3")
pytest.importorskip("torch")

from chasm import contract
from chasm.cli import app
from chasm.commands import job as job_cmd
from chasm.commands import runpod as runpod_cmd
from chasm.commands import train_remote
from chasm.compute import ComputeError, JobSpec, JobState, JobStatus, remote_train
from chasm.compute import remote_sam as rs
from chasm.compute.runpod import backend as backend_mod
from chasm.compute.runpod.api import GpuOffer, PodInfo
from chasm.compute.runpod.config import RunpodConfig
from chasm.train import remote as pod_mod
from tests.test_json_contract import check_fields
from tests.train_data import DAYS, write_dates, write_fits_day, write_mask

runner = CliRunner()
JOB = "20261209-0142-train-a1b2c3"
GB = 1_000_000_000
OFFERS = [
    GpuOffer("NVIDIA RTX A5000", "A5000", 24, 0.27, "HIGH", {"EU-RO-1": "HIGH"}),
    GpuOffer("NVIDIA A40", "A40", 48, 0.59, "LOW", {"EU-RO-1": "HIGH"}),
    GpuOffer("NVIDIA T4", "T4", 16, 0.2, "HIGH", {"EU-RO-1": "HIGH"}),
]
SMOKE = ["--dataset", "1112", "--limit", "2", "--max-resolution", "64"]


class FakeBackend:
    name = "runpod"

    def __init__(self, home: Path) -> None:
        self.home = home
        self.config = RunpodConfig(volume_id="vol123", datacenter="EU-RO-1")
        self.events: list[str] = []
        self.objects: dict[str, int] = {"checkpoints/sam_vit_h.pth": 2_564_550_879}
        self.capacity: int | None = 10
        self.uploaded: dict[str, bytes] = {}
        self.launched: list[JobSpec] = []
        self.audit_at_first_upload: list[str] | None = None
        self.state = JobState.SUCCEEDED
        self.outputs: Path | None = None
        self.pull_error: ComputeError | None = None

    def _audit_phases(self) -> list[str]:
        out: list[str] = []
        for f in sorted((self.home / "state" / "audit").glob("*.jsonl")):
            out += [json.loads(line)["phase"] for line in f.read_text().splitlines()]
        return out

    def gpu_offers(self, **kw: Any) -> list[GpuOffer]:
        self.events.append("gpu_offers")
        return list(OFFERS)

    def volume_objects(self) -> dict[str, int]:
        self.events.append("volume_objects")
        return dict(self.objects)

    def volume_capacity_gb(self) -> int | None:
        self.events.append("volume_capacity")
        return self.capacity

    def upload_file(self, local: Path, key: str, **kw: Any) -> str:
        if self.audit_at_first_upload is None:
            self.audit_at_first_upload = self._audit_phases()
        self.events.append(f"upload {key}")
        self.uploaded[key] = local.read_bytes()
        if kw.get("on_progress"):
            kw["on_progress"](local.stat().st_size)
        return "uploaded"

    def upload_dir(self, *a: Any, **k: Any) -> Any:
        raise AssertionError("not used by training")

    def object_exists(self, key: str) -> bool:
        return False

    def launch(self, spec: JobSpec, *, queue: bool = False) -> tuple[str, PodInfo]:
        self.events.append("launch")
        self.launched.append(spec)
        assert spec.job_id is not None
        return spec.job_id, PodInfo(id="pod1", name=spec.job_id, status="PROVISIONING", cost=0.27)

    def status(self, job_id: str) -> JobStatus:
        if job_id != JOB and job_id not in {s.job_id for s in self.launched if s.job_id}:
            return JobStatus(job_id, JobState.UNKNOWN, detail="no such job")
        return JobStatus(job_id, self.state, exit_code=0 if self.state is JobState.SUCCEEDED else 1)

    def pull(self, job_id: str, dest: Path, *, on_progress: Any = None) -> list[Path]:
        if self.pull_error:
            raise self.pull_error
        assert self.outputs is not None
        target = dest / job_id / "outputs"
        target.mkdir(parents=True)
        paths = []
        for f in sorted(self.outputs.iterdir()):
            (target / f.name).write_bytes(f.read_bytes())
            paths.append(target / f.name)
        return paths


@pytest.fixture(autouse=True)
def quiet(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for module in (job_cmd, runpod_cmd, train_remote):
        monkeypatch.setattr(module, "console", Console(width=300))
    for var in (
        "CHASM_GPU_TYPES",
        "CHASM_GPU_MAX_HOURS",
        "CHASM_GPU_INSTALL",
        "CHASM_RUNPOD_VOLUME_GB",
    ):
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
def data(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    for i, day in enumerate(DAYS):
        write_mask(root, day, i)
        write_fits_day(root, day)
    for name in ("971", "1112", "1407"):
        write_dates(root, name, DAYS)
    return root


def train(data: Path, *args: str, input: str | None = None) -> Any:
    base = ["train", "run", "--remote", "-d", str(data), "--max-hours", "0.5"]
    return runner.invoke(app, [*base, *args], input=input)


def doc(result: Any) -> dict[str, Any]:
    parsed: dict[str, Any] = json.loads(result.stdout)
    assert parsed["command"] == "train run"
    data: dict[str, Any] = parsed["data"]
    return data


# ---- --dry-run: everything, and Runpod is not contacted -------------------------------------


@pytest.fixture
def no_contact(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Any backend, wheel build or socket use during the test is a failure."""
    calls: list[str] = []

    def forbidden(*a: Any, **k: Any) -> Any:
        calls.append("contact")
        raise AssertionError("a dry run contacted a backend or the network")

    monkeypatch.setattr(backend_mod, "make_backend", forbidden)
    monkeypatch.setattr(job_cmd, "get_backend", forbidden)
    monkeypatch.setattr(rs, "build_wheel", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    return calls


def test_dry_run_prints_the_whole_plan_and_contacts_nothing(
    data: Path, no_contact: list[str], chasm_home: Path
) -> None:
    result = train(data, *SMOKE, "--dry-run")
    assert result.exit_code == 0, result.output
    out = result.stdout
    for needle in (
        "fade-in",  # the stage table
        "AIA/HMI maps (8 per day)",  # the upload plan
        "assumed",  # the volume is assumed, not read
        "fits",
        "worst case",
        "$0.25",  # 0.5 h x the offline default GPU price
        "python3 -m chasm.train.remote",
        "--max-resolution 64",
        "(a fresh id is drawn each time)",
    ):
        assert needle in out, needle
    assert no_contact == []
    assert not (chasm_home / "state").exists()  # no audit record: nothing was launched


def test_dry_run_json_matches_the_contract_and_varies_with_the_inputs(
    data: Path, no_contact: list[str]
) -> None:
    first = doc(train(data, *SMOKE, "--dry-run", "--json"))
    check_fields(first, contract.CONTRACT["train run"].variants["--remote"], "train run --remote")
    assert first["dryRun"] is True and first["launched"] is False and first["wheel"] is None
    assert first["maxHours"] == 0.5 and first["priceSource"] == "offline-table"
    assert first["worstCaseCost"] == pytest.approx(0.25)
    assert first["jobId"] in " ".join(first["command"])
    assert first["upload"]["files"] == 2 * 9 + 1 and first["days"]["used"] == 2
    assert first["volumeFit"]["measured"] is False and first["volumeFit"]["fits"] is True
    assert [s["resolution"] for s in first["stages"]][-1] == 64
    assert first["estimate"]["gpuHours"] == []  # a shortened run: no schedule estimate

    other = doc(
        train(
            data,
            "--dataset",
            "1112",
            "--max-hours",
            "2",
            "--gpu",
            "NVIDIA A100 80GB PCIe",
            "--dry-run",
            "--json",
        )
    )
    assert other["worstCaseCost"] == pytest.approx(4.4) and other["maxHours"] == 2.0
    assert other["upload"]["files"] > first["upload"]["files"]  # no --limit: all train days
    assert other["estimate"]["gpuHours"] == [3.0, 8.0] and other["estimate"]["cost"]
    assert other["gpuTypes"] == ["NVIDIA A100 80GB PCIe"]


def test_dry_run_needs_max_hours_like_a_real_launch(data: Path, no_contact: list[str]) -> None:
    result = runner.invoke(app, ["train", "run", "--remote", "-d", str(data), *SMOKE, "--dry-run"])
    assert result.exit_code == 2
    assert "--max-hours" in result.stderr and "--limit 16 --max-resolution 64" in result.stderr
    assert result.stdout == ""


def test_dry_run_that_would_not_fit_says_so_and_exits_1(data: Path, no_contact: list[str]) -> None:
    result = train(data, *SMOKE, "--dry-run", "--json", "--volume-gb", "3")
    assert result.exit_code == 1
    d = doc(result)
    assert d["volumeFit"]["fits"] is False and d["volumeFit"]["capacityBytes"] == 3 * GB
    assert "does not fit" in result.stderr and "volume create" in result.stderr


def test_remote_rejects_local_only_flags(data: Path, tmp_path: Path) -> None:
    for extra in (["--out", str(tmp_path / "o")], ["--resume"], ["--workers", "2"]):
        result = train(data, *SMOKE, "--dry-run", *extra)
        assert result.exit_code == 2 and "local runs" in result.stderr, extra


def test_a_local_run_still_needs_out() -> None:
    result = runner.invoke(app, ["train", "run", "--dry-run"])
    assert result.exit_code == 2 and "--out is required" in result.stderr


# ---- a real launch ---------------------------------------------------------------------


def test_launch_uploads_only_what_the_run_needs_then_launches_with_a_cap(
    data: Path, fake: FakeBackend
) -> None:
    result = train(data, *SMOKE, "--yes", "--json")
    assert result.exit_code == 0, result.output
    d = doc(result)
    check_fields(d, contract.CONTRACT["train run"].variants["--remote"], "train run --remote")
    assert d["launched"] is True and d["priceSource"] == "live-catalog"
    spec = fake.launched[0]
    assert spec.max_hours == 0.5 and spec.name == "train" and spec.job_id == d["jobId"]
    assert spec.gpu_types == ("NVIDIA RTX A5000",)  # the proposal: cheapest 24 GB class in stock
    assert d["worstCaseCost"] == pytest.approx(0.135)  # 0.5 h x the live $0.27
    assert spec.command[:3] == ("python3", "-m", "chasm.train.remote")
    # events: read-only inspection first, uploads after the audit record, launch last
    assert fake.events[:3] == ["gpu_offers", "volume_objects", "volume_capacity"]
    assert fake.events[-1] == "launch"
    assert fake.audit_at_first_upload == ["pending"]
    sent = sorted(k for k in fake.uploaded)
    assert len([k for k in sent if k.startswith("data/aia/")]) == 16
    assert len([k for k in sent if k.endswith(".npy")]) == 2
    assert [k for k in sent if k.startswith("data/train_days/")]
    assert len([k for k in sent if k.startswith("wheels/")]) == 1  # chasm itself
    assert all(k.startswith(("data/", "wheels/")) for k in sent)  # nothing else is sent
    assert d["volumeFit"]["measured"] is True and d["volumeFit"]["fits"] is True
    steps = json.loads(result.stdout)["nextSteps"]
    assert f"chasm train import {d['jobId']}" in steps[1] and steps[0].startswith("chasm job wait")


def test_launch_shows_the_worst_case_before_asking(
    data: Path, fake: FakeBackend, interactive: None
) -> None:
    result = train(data, *SMOKE, input="n\n")
    assert result.exit_code == 1 and fake.launched == [] and not fake.uploaded
    assert "worst case" in result.stdout and "up to $0.14 (0.5 h)" in result.stdout
    assert "Upload" in result.stdout and "launch this training job" in result.stdout


def test_unchanged_files_already_on_the_volume_are_skipped(data: Path, fake: FakeBackend) -> None:
    plan = remote_train.plan_training_upload(data, "1112", limit=2)
    fake.objects.update({i.key: i.size for i in plan.items if i.kind in ("fits", "mask")})
    result = train(data, *SMOKE, "--yes", "--json")
    assert result.exit_code == 0, result.output
    d = doc(result)
    assert d["upload"]["toUploadFiles"] == 1 and d["upload"]["alreadyThereFiles"] == 18
    assert list(fake.uploaded) != [] and not any(k.startswith("data/aia/") for k in fake.uploaded)


def test_a_run_that_does_not_fit_is_refused_before_anything_is_recorded_or_sent(
    data: Path, fake: FakeBackend, chasm_home: Path
) -> None:
    fake.objects["checkpoints/big.bin"] = 9 * GB
    result = train(data, *SMOKE, "--yes")
    assert result.exit_code == 1
    assert "does not fit" in result.stderr and "--limit" in result.stderr
    assert "big.bin" in result.stderr and "resizes and deletes nothing" in result.stderr
    assert fake.launched == [] and not fake.uploaded
    assert not (chasm_home / "state").exists()  # not even an audit record
    as_json = train(data, *SMOKE, "--yes", "--json")
    assert as_json.exit_code == 1 and doc(as_json)["volumeFit"]["fits"] is False


def test_the_volume_size_override_decides_the_fit(data: Path, fake: FakeBackend) -> None:
    fake.capacity = None  # the provider does not say
    assert train(data, *SMOKE, "--yes").exit_code == 1
    assert fake.launched == []
    assert train(data, *SMOKE, "--yes", "--volume-gb", "10").exit_code == 0
    assert len(fake.launched) == 1


def test_without_yes_and_without_a_terminal_nothing_is_uploaded(
    data: Path, fake: FakeBackend
) -> None:
    result = train(data, *SMOKE)
    assert result.exit_code == 1 and "pass --yes" in result.stderr
    assert fake.launched == [] and not fake.uploaded


def test_the_killswitch_blocks_the_launch_and_the_upload(
    data: Path, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHASM_GPU_DISABLE", "1")
    result = train(data, *SMOKE, "--yes")
    assert result.exit_code == 1 and "disabled" in result.stderr
    assert fake.launched == [] and not fake.uploaded


def test_an_upload_failure_means_no_launch(data: Path, fake: FakeBackend) -> None:
    def boom(local: Path, key: str, **kw: Any) -> str:
        raise ComputeError("S3 said no")

    fake.upload_file = boom  # type: ignore[method-assign]
    result = train(data, *SMOKE, "--yes")
    assert result.exit_code == 1 and "S3 said no" in result.stderr and fake.launched == []
    assert fake._audit_phases() == ["pending", "failed"]


def test_explicit_gpu_and_env_gpu_override_the_proposal(
    data: Path, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert train(data, *SMOKE, "--yes", "-g", "NVIDIA A40").exit_code == 0
    monkeypatch.setenv("CHASM_GPU_TYPES", "NVIDIA RTX A5000, NVIDIA A40")
    assert train(data, *SMOKE, "--yes").exit_code == 0
    assert [s.gpu_types for s in fake.launched] == [
        ("NVIDIA A40",),
        ("NVIDIA RTX A5000", "NVIDIA A40"),
    ]


def test_no_24gb_gpu_in_stock_asks_for_an_explicit_choice(
    data: Path, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fake, "gpu_offers", lambda **k: [OFFERS[2]])
    result = train(data, *SMOKE, "--yes")
    assert result.exit_code == 1 and "--gpu" in result.stderr and fake.launched == []


def test_a_provider_that_cannot_report_its_volume_is_refused(
    data: Path, monkeypatch: pytest.MonkeyPatch, fake: FakeBackend
) -> None:
    class Bare:
        name = "other"
        config = fake.config

    monkeypatch.setattr(job_cmd, "get_backend", lambda provider=None: Bare())
    result = train(data, *SMOKE, "--yes")
    assert result.exit_code == 1 and "can't upload data or report its volume" in result.stderr


# ---- train import ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The outputs/ folder of a really (tiny) trained job, made by the pod entry itself."""
    import tests.test_train_remote as pod_tests

    base = tmp_path_factory.mktemp("finished")
    root = base / "data"
    days = DAYS[:4]
    for i, day in enumerate(days):
        write_mask(root, day, i)
        write_fits_day(root, day)
    days_file = base / "days.txt"
    days_file.write_text("\n".join(days) + "\n")
    out = base / "jobs" / JOB / "outputs"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pod_mod, "TrainParams", pod_tests.StubParams)
        code = pod_mod.run(
            ["--data-dir", str(root), "--days-file", str(days_file), "--dataset", "1112",
             "--job-id", JOB, "--run-dir", str(base / "runs" / JOB), "--out", str(out),
             "--max-resolution", "16", "--seed", "1"]
        )  # fmt: skip
    assert code == 0
    return out


@pytest.fixture
def outputs(finished: Path, tmp_path: Path, fake: FakeBackend) -> Path:
    """A private copy of the finished outputs that the fake backend serves (tests may damage it)."""
    copy = tmp_path / "served"
    copy.mkdir()
    for f in finished.iterdir():
        (copy / f.name).write_bytes(f.read_bytes())
    fake.outputs = copy
    return copy


def do_import(*args: str) -> Any:
    return runner.invoke(app, ["train", "import", JOB, *args])


def test_import_validates_then_installs_the_run(outputs: Path, tmp_path: Path) -> None:
    dest = tmp_path / "run"
    result = do_import("--out", str(dest), "--json")
    assert result.exit_code == 0, result.output
    d = json.loads(result.stdout)["data"]
    check_fields(d, contract.CONTRACT["train import"].data, "train import")
    assert d["ok"] is True and d["problems"] == [] and d["jobId"] == JOB
    assert sorted(d["written"]) == ["done.json", "final_model.pt", "history.json", "run.json"]
    assert d["finalModel"]["parameters"] > 0 and d["stages"] == 3 and d["days"] == 4
    assert d["seed"] == 1 and d["seedFixed"] is True
    for name in d["written"]:
        assert (dest / name).read_bytes() == (outputs / name).read_bytes()
    assert not list(dest.glob("*.part"))
    # the model is usable by `train eval`
    from chasm.train import compat

    model, kind = compat.load_model(dest / "final_model.pt")
    assert kind == "checkpoint" and model is not None
    # a second import changes nothing
    again = json.loads(do_import("--out", str(dest), "--json").stdout)["data"]
    assert again["ok"] and again["written"] == [] and len(again["unchanged"]) == 4


def test_import_human_output_and_default_destination(
    outputs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = do_import()
    assert result.exit_code == 0, result.output
    assert (tmp_path / "processed_data" / "train_runs" / JOB / "final_model.pt").is_file()
    assert "Imported" in result.stdout and "parameters" in result.stdout
    assert "chasm train eval --model" in result.stdout


def corrupt(path: Path) -> None:
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    path.write_bytes(bytes(raw))


def refused(dest: Path, result: Any, needle: str) -> None:
    assert result.exit_code == 1, result.output
    assert needle in result.stderr, result.stderr
    assert not dest.exists() or not any(dest.iterdir())  # nothing written, no .part either


def test_import_refuses_a_corrupt_model(outputs: Path, tmp_path: Path) -> None:
    corrupt(outputs / "final_model.pt")
    dest = tmp_path / "run"
    refused(dest, do_import("--out", str(dest)), "sha256")


def test_import_refuses_a_truncated_model(outputs: Path, tmp_path: Path) -> None:
    model = outputs / "final_model.pt"
    model.write_bytes(model.read_bytes()[:1000])
    dest = tmp_path / "run"
    refused(dest, do_import("--out", str(dest)), "bytes")


def test_import_refuses_a_model_whose_hash_was_forged_but_that_does_not_load(
    outputs: Path, tmp_path: Path
) -> None:
    from chasm.train.importer import sha256_file

    model = outputs / "final_model.pt"
    model.write_bytes(b"not a checkpoint at all")
    done = json.loads((outputs / "done.json").read_text())
    done["finalModel"].update(bytes=model.stat().st_size, sha256=sha256_file(model))
    (outputs / "done.json").write_text(json.dumps(done))
    dest = tmp_path / "run"
    refused(dest, do_import("--out", str(dest)), "does not load")


def test_import_refuses_mismatched_parameters_and_counts(outputs: Path, tmp_path: Path) -> None:
    dest = tmp_path / "run"
    run = json.loads((outputs / "run.json").read_text())
    saved = (outputs / "run.json").read_text()
    run["params"]["lr"] = 0.5  # run.json now claims other parameters than the model carries
    (outputs / "run.json").write_text(json.dumps(run))
    refused(dest, do_import("--out", str(dest)), "different parameters")
    run = json.loads(saved)
    run["modelParameters"] += 1
    (outputs / "run.json").write_text(json.dumps(run))
    refused(dest, do_import("--out", str(dest)), "parameters")


def test_import_refuses_another_jobs_files_and_unfinished_runs(
    outputs: Path, tmp_path: Path
) -> None:
    dest = tmp_path / "run"
    done = json.loads((outputs / "done.json").read_text())
    done["jobId"] = "20260101-0000-train-ffffff"
    (outputs / "done.json").write_text(json.dumps(done))
    refused(dest, do_import("--out", str(dest)), "wrong job's files")
    done["jobId"] = JOB
    (outputs / "done.json").write_text(json.dumps(done))
    run = json.loads((outputs / "run.json").read_text())
    run["status"] = "running"
    (outputs / "run.json").write_text(json.dumps(run))
    refused(dest, do_import("--out", str(dest)), "completed")
    (outputs / "done.json").unlink()
    refused(dest, do_import("--out", str(dest)), "did not finish training")


def test_import_json_reports_the_refusal_as_data(outputs: Path, tmp_path: Path) -> None:
    corrupt(outputs / "final_model.pt")
    result = do_import("--out", str(tmp_path / "run"), "--json")
    assert result.exit_code == 1
    d = json.loads(result.stdout)["data"]
    check_fields(d, contract.CONTRACT["train import"].data, "train import")
    assert d["ok"] is False and d["problems"] and d["written"] == [] and d["finalModel"] is None


def test_import_keeps_a_different_file_unless_forced(outputs: Path, tmp_path: Path) -> None:
    dest = tmp_path / "run"
    dest.mkdir()
    (dest / "run.json").write_text("mine")
    result = do_import("--out", str(dest))
    assert result.exit_code == 1 and "--force" in result.stderr
    assert (dest / "run.json").read_text() == "mine" and not (dest / "final_model.pt").exists()
    forced = do_import("--out", str(dest), "--force", "--json")
    assert forced.exit_code == 0, forced.output
    assert json.loads(forced.stdout)["data"]["replaced"] == ["run.json"]
    assert (dest / "run.json").read_bytes() == (outputs / "run.json").read_bytes()


def test_import_of_a_job_that_did_not_succeed_or_does_not_exist(
    outputs: Path, fake: FakeBackend, tmp_path: Path
) -> None:
    fake.state = JobState.FAILED
    dest = tmp_path / "run"
    refused(dest, do_import("--out", str(dest)), "not succeeded")
    unknown = runner.invoke(app, ["train", "import", "20260101-0000-train-ffffff"])
    assert unknown.exit_code == 2 and "no such job" in unknown.stderr
    assert runner.invoke(app, ["train", "import", "../x"]).exit_code == 2


def test_import_with_a_download_failure_writes_nothing(
    outputs: Path, fake: FakeBackend, tmp_path: Path
) -> None:
    fake.pull_error = ComputeError("connection reset")
    dest = tmp_path / "run"
    refused(dest, do_import("--out", str(dest)), "connection reset")


def test_remote_text_in_a_refusal_cannot_restyle_or_clear_the_terminal(
    outputs: Path, tmp_path: Path
) -> None:
    done = json.loads((outputs / "done.json").read_text())
    done["jobId"] = "[/oops] [bold red]x[/bold red]\x1b[2J"
    (outputs / "done.json").write_text(json.dumps(done))
    result = do_import("--out", str(tmp_path / "run"))
    assert result.exit_code == 1 and "\x1b" not in result.stderr


# ---- schema ------------------------------------------------------------------------------


def test_schema_lists_import_and_the_remote_variant() -> None:
    result = runner.invoke(app, ["schema", "train", "import"])
    assert result.exit_code == 0
    flags = {
        f["name"] for f in json.loads(result.stdout)["data"]["commands"]["train import"]["flags"]
    }
    assert {"--out", "--force", "--provider", "--json"} <= flags
    result = runner.invoke(app, ["schema", "train", "run"])
    entry = json.loads(result.stdout)["data"]["commands"]["train run"]
    assert "--remote" in entry["dataVariants"]
    assert {"--remote", "--max-hours", "--gpu", "--dry-run", "--volume-gb"} <= {
        f["name"] for f in entry["flags"]
    }
