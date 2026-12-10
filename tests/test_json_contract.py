"""The machine contract: every command's `--json` output matches `chasm.contract`.

Real output, produced through CliRunner with the network, the Runpod backend and the SAM model
faked, is validated key by key and type by type against the documented fields. Also covered:
`--json` never prompts, stdout holds exactly one document, negative verdicts are data plus a
non-zero exit, and `chasm schema` reflects the live command tree.
"""

import hashlib
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import respx
import typer.main
from typer.testing import CliRunner

from chasm import contract, sam, zenodo
from chasm.cli import app
from chasm.commands import job as job_cmd
from chasm.compute import ComputeError, JobSpec, JobState, JobStatus
from chasm.compute.runpod.api import GpuOffer, PodInfo
from chasm.compute.runpod.config import RunpodConfig

runner = CliRunner()
JOB = "20261209-0142-sam-a1b2c3"
ENVELOPE = {"schemaVersion", "command", "data", "nextSteps"}


# ---- validation against the contract ---------------------------------------------------


def _type_ok(value: Any, type_name: str) -> bool:
    if type_name.endswith("|null"):
        return value is None or _type_ok(value, type_name[: -len("|null")])
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array<string>":
        return isinstance(value, list) and all(isinstance(v, str) for v in value)
    if type_name == "array<number>":
        return isinstance(value, list) and all(
            isinstance(v, int | float) and not isinstance(v, bool) for v in value
        )
    if type_name == "array<object>":
        return isinstance(value, list) and all(isinstance(v, dict) for v in value)
    raise AssertionError(f"contract uses an unknown type {type_name!r}")


def check_fields(value: dict[str, Any], fields: contract.Fields, where: str) -> None:
    """`value` has exactly the documented keys, each of the documented type (recursively)."""
    assert set(value) == {f.name for f in fields}, (
        f"{where}: keys {sorted(value)} != documented {sorted(f.name for f in fields)}"
    )
    for f in fields:
        item = value[f.name]
        assert _type_ok(item, f.type), f"{where}.{f.name}: {item!r} is not {f.type}"
        if not f.fields or item is None:
            continue
        if isinstance(item, dict):
            check_fields(item, f.fields, f"{where}.{f.name}")
        else:
            for i, element in enumerate(item):
                check_fields(element, f.fields, f"{where}.{f.name}[{i}]")


def parse(result: Any) -> dict[str, Any]:
    """stdout is exactly one JSON document and nothing else."""
    doc: dict[str, Any] = json.loads(result.stdout)
    assert set(doc) == ENVELOPE
    assert doc["schemaVersion"] == contract.SCHEMA_VERSION
    assert isinstance(doc["nextSteps"], list)
    assert all(isinstance(s, str) for s in doc["nextSteps"])
    return doc


def assert_contract(result: Any, path: str, *, exit_code: int = 0) -> dict[str, Any]:
    assert result.exit_code == exit_code, (result.stdout, result.stderr)
    doc = parse(result)
    assert doc["command"] == path
    check_fields(doc["data"], contract.CONTRACT[path].data, path)
    return doc


# ---- fakes -----------------------------------------------------------------------------

OFFERS = [
    GpuOffer("NVIDIA A40", "A40", 48, 0.59, "LOW", {"EU-RO-1": "HIGH"}),
    GpuOffer("NVIDIA T4", "T4", 16, 0.2, "HIGH", {"EU-RO-1": "HIGH"}),
]
STARTED = datetime(2026, 12, 9, 1, 43, tzinfo=UTC)


class FakeBackend:
    name = "runpod"

    def __init__(self) -> None:
        self.config = RunpodConfig(volume_id="vol123", datacenter="EU-RO-1")
        self.jobs: list[JobStatus] = []
        self.statuses: dict[str, JobStatus] = {}
        self.log_text = "line one\nline two\n"
        self.launched: list[JobSpec] = []
        self.cancelled: list[str] = []

    def gpu_offers(
        self, *, cloud: str = "SECURE", count: int = 1, availability: bool = True
    ) -> list[GpuOffer]:
        return list(OFFERS)

    def launch(self, spec: JobSpec, *, queue: bool = False) -> tuple[str, PodInfo]:
        self.launched.append(spec)
        return JOB, PodInfo(id="pod1", name=JOB, status="PROVISIONING", cost=0.59)

    def list_jobs(self) -> list[JobStatus]:
        return list(self.jobs)

    def status(self, job_id: str) -> JobStatus:
        return self.statuses[job_id]

    def logs(self, job_id: str, *, tail: int | None = None) -> str:
        return self.log_text

    def cancel(self, job_id: str) -> None:
        self.cancelled.append(job_id)

    def pull(self, job_id: str, dest: Path, *, on_progress: Any = None) -> list[Path]:
        if on_progress:
            on_progress(123)
        return [dest / job_id / "status.json", dest / job_id / "outputs" / "a.npz"]


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    fake = FakeBackend()
    monkeypatch.setattr(job_cmd, "get_backend", lambda provider=None: fake)
    return fake


def _status(state: JobState, **kw: Any) -> JobStatus:
    return JobStatus(JOB, state, started_at=STARTED, machine_id="pod1", **kw)


# ---- sam / zenodo network fakes --------------------------------------------------------

README = f"""
- `vit_l`: [ViT-L SAM model.]({sam.BASE_URL}/sam_vit_l_0b3195.pth)
- `vit_b`: [ViT-B SAM model.]({sam.BASE_URL}/sam_vit_b_01ec64.pth)
"""
CATALOG = sam.parse_catalog(README)
VIT_B = sam.find_checkpoint("vit_b", CATALOG)
BODY = b"x" * 2048


@pytest.fixture
def sam_net() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.get(sam.CATALOG_URL).respond(text=README)
        for c in CATALOG:
            router.head(c.url).respond(headers={"content-length": str(len(BODY))})
        router.get(VIT_B.url).respond(content=BODY)
        yield router


RECORD = "123"
README_MD = b"# hello\n"


def _entry(key: str, body: bytes) -> dict[str, object]:
    return {
        "key": key,
        "size": len(body),
        "checksum": "md5:" + hashlib.md5(body).hexdigest(),
        "links": {"self": f"{zenodo.API_BASE}/records/{RECORD}/files/{key}/content"},
    }


@pytest.fixture
def zenodo_net() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.get(f"{zenodo.API_BASE}/records/{RECORD}").respond(
            json={
                "id": int(RECORD),
                "metadata": {"title": "Test record"},
                "files": [_entry("README.md", README_MD), _entry("notes.txt", b"abc")],
            }
        )
        router.get(f"{zenodo.API_BASE}/records/{RECORD}/files/README.md/content").respond(
            content=README_MD
        )
        router.get(f"{zenodo.API_BASE}/records/{RECORD}/files/notes.txt/content").respond(
            content=b"abc"
        )
        yield router


# ---- the contract itself ---------------------------------------------------------------


def test_contract_matches_the_live_command_tree() -> None:
    live = {path for path, _ in contract.iter_commands(typer.main.get_command(app))}
    assert live == set(contract.CONTRACT)


def test_every_data_command_has_a_json_flag() -> None:
    root = typer.main.get_command(app)
    for path, cmd in contract.iter_commands(root):
        if path == "schema":
            continue
        flags = {p.opts[0] for p in cmd.params if getattr(p, "opts", None)}
        assert "--json" in flags, f"{path} has no --json"


def test_hidden_aliases_are_not_in_the_contract() -> None:
    assert "job ls" not in contract.CONTRACT
    assert "job pull" not in contract.CONTRACT


# ---- chasm schema ----------------------------------------------------------------------


def test_schema_lists_every_command_with_flags() -> None:
    result = runner.invoke(app, ["schema"])
    doc = assert_contract(result, "schema")
    commands = doc["data"]["commands"]
    assert set(commands) == set(contract.CONTRACT)
    submit = commands["job submit"]
    assert set(submit) == {"summary", "data", "exitCodes", "nextSteps", "flags"}
    flags = {f["name"]: f for f in submit["flags"]}
    assert flags["--max-hours"]["env"] == "CHASM_GPU_MAX_HOURS"
    assert flags["--max-hours"]["type"] == "number"
    assert flags["--gpu"]["multiple"] is True
    assert flags["--cloud"]["type"].startswith("choice")
    assert flags["--json"]["env"] == "CHASM_JSON"
    assert flags["command"]["kind"] == "argument"


def test_schema_for_one_command_and_for_a_group() -> None:
    one = parse(runner.invoke(app, ["schema", "job", "status"]))
    assert set(one["data"]["commands"]) == {"job status"}
    group = parse(runner.invoke(app, ["schema", "job"]))
    assert set(group["data"]["commands"]) == {p for p in contract.CONTRACT if p.startswith("job ")}


def test_schema_unknown_command_is_a_usage_error() -> None:
    result = runner.invoke(app, ["schema", "job", "nope"])
    assert result.exit_code == 2
    assert result.stdout == ""
    assert "Unknown command" in result.stderr


# ---- gpu -------------------------------------------------------------------------------


def test_gpu_types(backend: FakeBackend) -> None:
    doc = assert_contract(runner.invoke(app, ["runpod", "gpus", "--json"]), "runpod gpus")
    assert [g["id"] for g in doc["data"]["gpus"]] == ["NVIDIA A40", "NVIDIA T4"]
    assert doc["data"]["scope"] == "inStock"
    assert doc["data"]["datacenter"] == "EU-RO-1"
    assert doc["nextSteps"] and doc["nextSteps"][0].startswith('chasm job submit -g "NVIDIA A40"')


def test_gpu_types_empty_is_data_not_an_error(backend: FakeBackend) -> None:
    backend.config = RunpodConfig(volume_id="vol123", datacenter="NOWHERE-1")
    result = runner.invoke(app, ["runpod", "gpus", "--json"])
    doc = assert_contract(result, "runpod gpus")
    assert doc["data"]["gpus"] == []
    assert "No GPUs are in stock" in result.stderr


def test_gpu_submit_dry_run(backend: FakeBackend) -> None:
    args = ["job", "submit", "-g", "NVIDIA A40", "--max-hours", "12", "--no-install", "--json"]
    result = runner.invoke(app, [*args, "--dry-run", "--", "python", "-c", "pass"])
    doc = assert_contract(result, "job submit")
    data = doc["data"]
    assert (data["dryRun"], data["launched"], data["jobId"], data["podId"]) == (
        True,
        False,
        None,
        None,
    )
    assert data["pricePerHour"] == {"min": 0.59, "max": 0.59}
    assert data["worstCaseCost"] == pytest.approx(0.59 * 12)
    assert data["command"] == ["python", "-c", "pass"]
    assert backend.launched == []


def test_gpu_submit_dry_run_varies_with_its_inputs(backend: FakeBackend) -> None:
    a = runner.invoke(
        app, ["job", "submit", "-g", "NVIDIA A40", "--no-install", "--json", "--dry-run", "--", "x"]
    )
    b = runner.invoke(
        app,
        [
            "job",
            "submit",
            "-g",
            "NVIDIA T4",
            "--count",
            "2",
            "--no-install",
            "--json",
            "--dry-run",
            "--max-hours",
            "3",
            "--",
            "y",
        ],
    )
    da, db = parse(a)["data"], parse(b)["data"]
    assert da["pricePerHour"] != db["pricePerHour"]
    assert db["pricePerHour"] == {"min": 0.4, "max": 0.4}
    assert db["gpuCount"] == 2
    assert da["worstCaseCost"] is None
    assert db["worstCaseCost"] == pytest.approx(1.2)


def test_gpu_submit_launch(backend: FakeBackend) -> None:
    args = ["job", "submit", "-g", "NVIDIA A40", "--no-install", "--json", "--yes", "--", "x"]
    doc = assert_contract(runner.invoke(app, args), "job submit")
    data = doc["data"]
    assert (data["launched"], data["jobId"], data["podId"], data["hourlyCost"]) == (
        True,
        JOB,
        "pod1",
        0.59,
    )
    assert doc["nextSteps"] == [
        f"chasm job {v} {JOB}" for v in ("status", "logs", "download", "cancel")
    ]
    assert len(backend.launched) == 1


def test_gpu_list(backend: FakeBackend) -> None:
    backend.jobs = [
        _status(JobState.RUNNING, hourly_cost=0.59),
        _status(JobState.SUCCEEDED, exit_code=0),
    ]
    doc = assert_contract(runner.invoke(app, ["job", "list", "--json"]), "job list")
    assert [j["state"] for j in doc["data"]["jobs"]] == ["running", "succeeded"]
    assert doc["data"]["jobs"][0]["startedAt"] == "2026-12-09T01:43:00Z"
    assert doc["nextSteps"] == [f"chasm job status {JOB}"]


def test_gpu_list_empty(backend: FakeBackend) -> None:
    doc = assert_contract(runner.invoke(app, ["job", "list", "--json"]), "job list")
    assert doc["data"]["jobs"] == [] and doc["nextSteps"] == []


def test_gpu_list_hidden_alias_also_speaks_json(backend: FakeBackend) -> None:
    assert_contract(runner.invoke(app, ["job", "ls", "--json"]), "job list")


@pytest.mark.parametrize(
    ("state", "exit_code"),
    [
        (JobState.PENDING, 0),
        (JobState.RUNNING, 0),
        (JobState.SUCCEEDED, 0),
        (JobState.FAILED, 1),
        (JobState.CANCELLED, 1),
        (JobState.UNKNOWN, 2),
    ],
)
def test_gpu_status_verdict_is_data_and_exit_code(
    backend: FakeBackend, state: JobState, exit_code: int
) -> None:
    backend.statuses[JOB] = _status(state, detail="because")
    result = runner.invoke(app, ["job", "status", JOB, "--json"])
    doc = assert_contract(result, "job status", exit_code=exit_code)
    assert doc["data"]["state"] == state.value
    assert doc["data"]["detail"] == "because"


def test_gpu_status_next_steps_follow_the_state(backend: FakeBackend) -> None:
    backend.statuses[JOB] = _status(JobState.SUCCEEDED, exit_code=0)
    doc = parse(runner.invoke(app, ["job", "status", JOB, "--json"]))
    assert doc["nextSteps"] == [f"chasm job download {JOB}"]


def test_gpu_logs(backend: FakeBackend) -> None:
    doc = assert_contract(runner.invoke(app, ["job", "logs", JOB, "--json"]), "job logs")
    assert doc["data"] == {"jobId": JOB, "text": "line one\nline two\n"}


def test_gpu_download(backend: FakeBackend, tmp_path: Path) -> None:
    result = runner.invoke(app, ["job", "download", JOB, "-o", str(tmp_path), "--json"])
    doc = assert_contract(result, "job download")
    assert doc["data"]["totalBytes"] == 123
    assert len(doc["data"]["files"]) == 2
    assert doc["data"]["outDir"] == str((tmp_path / JOB).resolve())


def test_gpu_download_hidden_alias(backend: FakeBackend, tmp_path: Path) -> None:
    result = runner.invoke(app, ["job", "pull", JOB, "-o", str(tmp_path), "--json"])
    assert_contract(result, "job download")


def test_gpu_cancel(backend: FakeBackend) -> None:
    doc = assert_contract(
        runner.invoke(app, ["job", "cancel", JOB, "--yes", "--json"]), "job cancel"
    )
    assert doc["data"] == {"jobId": JOB, "cancelled": True}
    assert backend.cancelled == [JOB]


def test_gpu_errors_leave_stdout_empty(
    backend: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(job_id: str) -> JobStatus:
        raise ComputeError("the API is down")

    monkeypatch.setattr(backend, "status", boom)
    result = runner.invoke(app, ["job", "status", JOB, "--json"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "the API is down" in result.stderr


def test_remote_text_is_control_stripped_in_json(backend: FakeBackend) -> None:
    backend.statuses[JOB] = _status(JobState.FAILED, detail="a\x1b[2Jb\x07c")
    backend.log_text = "x\x1b[31mred\x1b[0m\n"
    status = runner.invoke(app, ["job", "status", JOB, "--json"])
    logs = runner.invoke(app, ["job", "logs", JOB, "--json"])
    assert parse(status)["data"]["detail"] == "abc"
    assert parse(logs)["data"]["text"] == "xred\n"
    assert "\x1b" not in status.stdout + logs.stdout


# ---- --json never prompts --------------------------------------------------------------


def test_json_submit_needs_yes_not_a_prompt(backend: FakeBackend) -> None:
    result = runner.invoke(
        app, ["job", "submit", "-g", "NVIDIA A40", "--no-install", "--json", "--", "x"]
    )
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "--json never prompts" in result.stderr
    assert backend.launched == []


def test_json_cancel_needs_yes(backend: FakeBackend) -> None:
    result = runner.invoke(app, ["job", "cancel", JOB, "--json"])
    assert result.exit_code == 1 and result.stdout == ""
    assert backend.cancelled == []


def test_json_sam_download_needs_a_name(sam_net: respx.MockRouter, tmp_path: Path) -> None:
    result = runner.invoke(app, ["sam", "download", "--json", "-o", str(tmp_path)])
    assert result.exit_code == 1 and result.stdout == ""
    assert "needs a checkpoint name" in result.stderr


def test_json_zenodo_download_all_needs_yes(zenodo_net: respx.MockRouter, tmp_path: Path) -> None:
    result = runner.invoke(app, ["zenodo", "download", "-r", RECORD, "-o", str(tmp_path), "--json"])
    assert result.exit_code == 1 and result.stdout == ""
    assert not (tmp_path / "README.md").exists()


def test_chasm_json_env_turns_json_on(
    backend: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHASM_JSON", "1")
    assert_contract(runner.invoke(app, ["job", "list"]), "job list")


# ---- sam -------------------------------------------------------------------------------


def test_sam_list(sam_net: respx.MockRouter) -> None:
    doc = assert_contract(runner.invoke(app, ["sam", "list", "--json"]), "sam list")
    keys = [c["key"] for c in doc["data"]["checkpoints"]]
    assert keys == ["vit_b", "vit_l"]
    assert doc["data"]["checkpoints"][0]["sizeBytes"] == len(BODY)
    assert doc["data"]["checkpoints"][0]["recommendation"] is not None
    assert doc["nextSteps"] == ["chasm sam download vit_b"]


def test_sam_download_and_skip(sam_net: respx.MockRouter, tmp_path: Path) -> None:
    args = ["sam", "download", "vit_b", "-o", str(tmp_path), "--json"]
    first = assert_contract(runner.invoke(app, args), "sam download")
    assert first["data"]["status"] == "downloaded"
    assert (tmp_path / VIT_B.filename).read_bytes() == BODY
    second = assert_contract(runner.invoke(app, args), "sam download")
    assert second["data"]["status"] == "skipped"
    assert second["nextSteps"] == ["chasm sam process-swpc data/drawings -c vit_b"]


def test_sam_download_unknown_name_is_an_error(sam_net: respx.MockRouter, tmp_path: Path) -> None:
    result = runner.invoke(app, ["sam", "download", "nope", "-o", str(tmp_path), "--json"])
    assert result.exit_code == 1 and result.stdout == ""


@pytest.fixture
def swpc_workspace(tmp_path: Path) -> Path:
    pytest.importorskip("cv2")
    pytest.importorskip("torch")
    import cv2
    import numpy as np

    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt" / "sam_vit_b_01ec64.pth").write_bytes(b"not a checkpoint")
    for rel in ("2017/a.png", "b.png"):
        path = tmp_path / "drawings" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), np.zeros((8, 8, 3), dtype=np.uint8))
    return tmp_path


def _process_args(ws: Path, *extra: str) -> list[str]:
    return [
        "sam",
        "process-swpc",
        str(ws / "drawings"),
        "-o",
        str(ws / "out"),
        "--checkpoint-dir",
        str(ws / "ckpt"),
        "--device",
        "cpu",
        "--json",
        *extra,
    ]


def test_process_swpc_dry_run_plan(swpc_workspace: Path) -> None:
    result = runner.invoke(app, _process_args(swpc_workspace, "--dry-run"))
    data = assert_contract(result, "sam process-swpc")["data"]
    assert data["dryRun"] is True
    assert (data["found"], data["toProcess"], data["skipped"], data["done"]) == (2, 2, 0, 0)
    assert data["plan"] == [
        {"image": "2017/a.png", "output": "2017/a-SAM_masks.npz"},
        {"image": "b.png", "output": "b-SAM_masks.npz"},
    ]
    assert not (swpc_workspace / "out").exists()


def test_process_swpc_run_summary(swpc_workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from chasm.sam import model

    class Gen:
        def generate(self, image: Any) -> list[dict[str, Any]]:
            return [{"segmentation": np.ones((8, 8), dtype=bool), "area": 64}]

    monkeypatch.setattr(model, "build_mask_generator", lambda *a, **k: Gen())
    result = runner.invoke(app, _process_args(swpc_workspace))
    data = assert_contract(result, "sam process-swpc")["data"]
    assert (data["done"], data["failed"], data["failures"], data["plan"]) == (2, 0, [], [])
    assert (swpc_workspace / "out" / "2017" / "a-SAM_masks.npz").is_file()


def test_process_swpc_failure_is_data_and_exit_1(
    swpc_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chasm.sam import model

    class Gen:
        def generate(self, image: Any) -> list[dict[str, Any]]:
            raise RuntimeError("out of memory")

    monkeypatch.setattr(model, "build_mask_generator", lambda *a, **k: Gen())
    result = runner.invoke(app, _process_args(swpc_workspace))
    data = assert_contract(result, "sam process-swpc", exit_code=1)["data"]
    assert (data["done"], data["failed"]) == (0, 2)
    assert {f["image"].endswith(("a.png", "b.png")) for f in data["failures"]} == {True}
    assert "out of memory" in data["failures"][0]["error"]


def test_process_swpc_nothing_to_do(swpc_workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from chasm.sam import model

    class Gen:
        def generate(self, image: Any) -> list[dict[str, Any]]:
            return [{"segmentation": np.ones((8, 8), dtype=bool), "area": 1}]

    monkeypatch.setattr(model, "build_mask_generator", lambda *a, **k: Gen())
    assert runner.invoke(app, _process_args(swpc_workspace)).exit_code == 0
    again = runner.invoke(app, _process_args(swpc_workspace))
    data = assert_contract(again, "sam process-swpc")["data"]
    assert (data["toProcess"], data["skipped"], data["done"]) == (0, 2, 0)


# ---- zenodo ----------------------------------------------------------------------------


def test_zenodo_list(zenodo_net: respx.MockRouter) -> None:
    doc = assert_contract(
        runner.invoke(app, ["zenodo", "list", "-r", RECORD, "--json"]), "zenodo list"
    )
    assert {f["name"] for f in doc["data"]["files"]} == {"README.md", "notes.txt"}
    assert doc["data"]["totalBytes"] == len(README_MD) + 3
    assert doc["nextSteps"][0].startswith("chasm zenodo download ")


def test_zenodo_download_summary(zenodo_net: respx.MockRouter, tmp_path: Path) -> None:
    args = ["zenodo", "download", "README.md", "-r", RECORD, "-o", str(tmp_path), "--json"]
    first = assert_contract(runner.invoke(app, args), "zenodo download")
    assert first["data"]["downloaded"] == ["README.md"]
    assert first["data"]["skipped"] == []
    assert (tmp_path / "README.md").read_bytes() == README_MD
    second = assert_contract(runner.invoke(app, args), "zenodo download")
    assert second["data"]["downloaded"] == [] and second["data"]["skipped"] == ["README.md"]


def test_zenodo_download_dry_run(zenodo_net: respx.MockRouter, tmp_path: Path) -> None:
    args = ["zenodo", "download", "-r", RECORD, "-o", str(tmp_path), "--json", "--dry-run"]
    data = assert_contract(runner.invoke(app, args), "zenodo download")["data"]
    assert data["dryRun"] is True
    assert {p["name"] for p in data["pending"]} == {"README.md", "notes.txt"}
    assert data["downloaded"] == []
    assert not (tmp_path / "README.md").exists()


def test_zenodo_download_failure_is_data_and_exit_1(
    zenodo_net: respx.MockRouter, tmp_path: Path
) -> None:
    zenodo_net.get(f"{zenodo.API_BASE}/records/{RECORD}/files/README.md/content").respond(500)
    args = ["zenodo", "download", "README.md", "-r", RECORD, "-o", str(tmp_path), "--json"]
    doc = assert_contract(runner.invoke(app, args), "zenodo download", exit_code=1)
    assert doc["data"]["failed"] == ["README.md"]
