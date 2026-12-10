"""`chasm sam import`: validate a remote job's masks and move the good ones into place."""

import json
import pickle
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rich.console import Console
from typer.testing import CliRunner

pytest.importorskip("boto3")

from chasm import contract
from chasm.cli import app
from chasm.commands import sam as sam_cmd
from chasm.compute import ComputeError, JobState, JobStatus
from chasm.compute.runpod import backend as backend_mod
from chasm.data import swpc
from chasm.data.npz import save_npz
from chasm.sam import importer
from tests.test_json_contract import check_fields

runner = CliRunner()
JOB = "20261209-0142-sam-a1b2c3"


def mask(value: bool = True) -> Any:
    seg = np.zeros((6, 6), dtype=bool)
    seg[0, 0] = value
    return np.array({"segmentation": seg, "area": 1}, dtype=object)


def write_valid(path: Path, n: int = 2, value: bool = True) -> None:
    save_npz(path, **{f"arr_{i}": mask(value) for i in range(n)})


class Marker:
    """Unpickling this would run code: the importer must refuse the file instead."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> Any:
        return (exec, (f"open({str(self.marker)!r}, 'w').write('pwned')",))


def write_evil(path: Path, marker: Path) -> None:
    good = path.with_name("_good.npz")
    save_npz(good, arr_0=mask())
    raw = zipfile.ZipFile(good).read("arr_0.npy")
    good.unlink()
    evil = raw[: raw.index(b"\n") + 1] + pickle.dumps(Marker(marker))
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("arr_0.npy", evil)


@pytest.fixture
def outputs(tmp_path: Path) -> Path:
    out = tmp_path / "outputs"
    write_valid(out / "2017" / "a-SAM_masks.npz")
    write_valid(out / "2017" / "b-SAM_masks.npz", n=1)
    write_valid(out / "2018" / "c-SAM_masks.npz")
    (out / "2017" / "notes.txt").write_text("not a mask file")
    return out


# ---- domain -------------------------------------------------------------------------------


def test_imports_into_the_year_folders_the_gui_reads(outputs: Path, tmp_path: Path) -> None:
    dest = tmp_path / "processed_data"
    report = importer.import_outputs(outputs, dest)
    assert sorted(report.imported) == [
        "2017/a-SAM_masks.npz",
        "2017/b-SAM_masks.npz",
        "2018/c-SAM_masks.npz",
    ]
    assert (report.found, report.masks, report.ok) == (3, 5, True)
    assert not list(dest.rglob("*.part")) and not (dest / "2017" / "notes.txt").exists()
    assert swpc.check_sam_mask_file(dest / "2017" / "a-SAM_masks.npz") == 2


def test_year_filter_counts_the_rest(outputs: Path, tmp_path: Path) -> None:
    report = importer.import_outputs(outputs, tmp_path / "d", year="2018")
    assert report.imported == ["2018/c-SAM_masks.npz"]
    assert (report.found, report.other_years) == (1, 2)


def test_rerun_leaves_identical_files_alone(outputs: Path, tmp_path: Path) -> None:
    dest = tmp_path / "d"
    importer.import_outputs(outputs, dest)
    stamp = (dest / "2017" / "a-SAM_masks.npz").stat().st_mtime_ns
    again = importer.import_outputs(outputs, dest)
    assert (again.imported, len(again.unchanged), again.ok) == ([], 3, True)
    assert (dest / "2017" / "a-SAM_masks.npz").stat().st_mtime_ns == stamp


def test_a_different_existing_file_is_kept_unless_forced(outputs: Path, tmp_path: Path) -> None:
    dest = tmp_path / "d"
    write_valid(dest / "2017" / "a-SAM_masks.npz", n=1, value=False)
    before = (dest / "2017" / "a-SAM_masks.npz").read_bytes()
    report = importer.import_outputs(outputs, dest, year="2017")
    assert report.conflicts == ["2017/a-SAM_masks.npz"] and not report.ok
    assert (dest / "2017" / "a-SAM_masks.npz").read_bytes() == before
    forced = importer.import_outputs(outputs, dest, year="2017", force=True)
    assert forced.replaced == ["2017/a-SAM_masks.npz"] and forced.ok
    assert swpc.check_sam_mask_file(dest / "2017" / "a-SAM_masks.npz") == 2


def test_corrupt_and_hostile_files_are_reported_not_imported(outputs: Path, tmp_path: Path) -> None:
    (outputs / "2017" / "junk-SAM_masks.npz").write_bytes(b"not a zip")
    marker = tmp_path / "marker.txt"
    write_evil(outputs / "2017" / "evil-SAM_masks.npz", marker)
    save_npz(outputs / "2017" / "bad-SAM_masks.npz", arr_0=np.ones(3))
    dest = tmp_path / "d"
    report = importer.import_outputs(outputs, dest, year="2017")
    assert not marker.exists()  # nothing was executed
    assert sorted(f for f, _ in report.unreadable) == [
        "2017/bad-SAM_masks.npz",
        "2017/evil-SAM_masks.npz",
        "2017/junk-SAM_masks.npz",
    ]
    assert sorted(report.imported) == ["2017/a-SAM_masks.npz", "2017/b-SAM_masks.npz"]
    assert not report.ok
    assert not any("evil" in p.name or "junk" in p.name for p in dest.rglob("*.npz"))


def test_missing_outputs_compares_against_local_drawings(outputs: Path, tmp_path: Path) -> None:
    drawings = tmp_path / "drawings"
    for name in ("a.png", "b.png", "missing.png"):
        (drawings / "2017").mkdir(parents=True, exist_ok=True)
        (drawings / "2017" / name).write_bytes(b"x")
    report = importer.import_outputs(outputs, tmp_path / "d", year="2017", drawings=drawings)
    assert report.missing == ["2017/missing.png"]
    assert importer.import_outputs(outputs, tmp_path / "d2", drawings=None).missing is None


def test_no_outputs_folder_is_an_empty_report(tmp_path: Path) -> None:
    report = importer.import_outputs(tmp_path / "nope", tmp_path / "d")
    assert report.found == 0 and not report.ok


# ---- CLI ----------------------------------------------------------------------------------


class FakeBackend:
    def __init__(self, source: Path) -> None:
        self.source = source
        self.state = JobState.SUCCEEDED
        self.error: ComputeError | None = None
        self.pulled: list[str] = []

    def status(self, job_id: str) -> JobStatus:
        return JobStatus(
            job_id, self.state, detail="no such job" if self.state.value == "unknown" else None
        )

    def pull(self, job_id: str, dest: Path, *, on_progress: Any = None) -> list[Path]:
        if self.error:
            raise self.error
        self.pulled.append(job_id)
        target = dest / job_id / "outputs"
        for f in self.source.rglob("*"):
            if f.is_file():
                (target / f.relative_to(self.source)).parent.mkdir(parents=True, exist_ok=True)
                (target / f.relative_to(self.source)).write_bytes(f.read_bytes())
        return []


@pytest.fixture(autouse=True)
def quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sam_cmd, "console", Console(width=300))


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, outputs: Path) -> FakeBackend:
    backend = FakeBackend(outputs)
    monkeypatch.setattr(backend_mod, "make_backend", lambda: backend)
    return backend


def run(tmp_path: Path, *args: str) -> Any:
    return runner.invoke(
        app,
        ["sam", "import", JOB, "--dest", str(tmp_path / "processed_data"),
         "--drawings", str(tmp_path / "nodrawings"), *args],
    )  # fmt: skip


def test_cli_imports_and_points_at_the_gui(fake: FakeBackend, tmp_path: Path) -> None:
    result = run(tmp_path, "--year", "2017")
    assert result.exit_code == 0, result.output
    assert "2 mask file(s)" in result.output and "2 imported" in result.output
    assert "chasm gui --sam-masks" in result.output
    assert (tmp_path / "processed_data" / "2017" / "a-SAM_masks.npz").is_file()
    assert not (tmp_path / "processed_data" / "2018").exists()


def test_cli_json_matches_the_contract(fake: FakeBackend, tmp_path: Path) -> None:
    (fake.source / "2017" / "junk-SAM_masks.npz").write_bytes(b"not a zip")
    result = run(tmp_path, "--year", "2017", "--json")
    assert result.exit_code == 1  # one unreadable file
    doc = json.loads(result.stdout)
    check_fields(doc["data"], contract.CONTRACT["sam import"].data, "sam import")
    data = doc["data"]
    assert (data["found"], data["imported"], data["masks"]) == (3, 2, 3)
    assert [u["file"] for u in data["unreadable"]] == ["2017/junk-SAM_masks.npz"]
    assert data["missingOutputs"] is None and doc["nextSteps"][0].startswith("chasm gui")


def test_cli_conflict_exits_one_and_force_resolves(fake: FakeBackend, tmp_path: Path) -> None:
    write_valid(tmp_path / "processed_data" / "2017" / "a-SAM_masks.npz", n=1, value=False)
    first = run(tmp_path, "--year", "2017")
    assert first.exit_code == 1 and "use --force" in first.output
    assert run(tmp_path, "--year", "2017", "--force").exit_code == 0


def test_cli_lists_drawings_still_missing_masks(fake: FakeBackend, tmp_path: Path) -> None:
    (tmp_path / "nodrawings").mkdir()
    for n in ("a.png", "zzz.png"):
        (tmp_path / "nodrawings" / "2017").mkdir(exist_ok=True)
        (tmp_path / "nodrawings" / "2017" / n).write_bytes(b"x")
    result = run(tmp_path, "--year", "2017", "--json")
    assert json.loads(result.stdout)["data"]["missingOutputs"] == ["2017/zzz.png"]


def test_cli_nothing_found_is_an_error(fake: FakeBackend, tmp_path: Path) -> None:
    result = run(tmp_path, "--year", "2019")
    assert result.exit_code == 1 and "No SAM mask files" in result.output


def test_cli_unknown_job_exits_two(fake: FakeBackend, tmp_path: Path) -> None:
    fake.state = JobState.UNKNOWN
    result = run(tmp_path)
    assert result.exit_code == 2 and fake.pulled == []


def test_cli_unfinished_job_warns_but_imports(fake: FakeBackend, tmp_path: Path) -> None:
    fake.state = JobState.RUNNING
    result = run(tmp_path, "--year", "2017")
    assert result.exit_code == 0 and "running" in result.output


def test_cli_pull_failure(fake: FakeBackend, tmp_path: Path) -> None:
    fake.error = ComputeError("Runpod S3 rejected the keys")
    result = run(tmp_path)
    assert result.exit_code == 1 and "rejected the keys" in result.output


@pytest.mark.parametrize("year", ["17", "2017/..", "abcd"])
def test_cli_bad_year_exits_two(fake: FakeBackend, tmp_path: Path, year: str) -> None:
    assert run(tmp_path, "--year", year).exit_code == 2 and fake.pulled == []


@pytest.mark.parametrize("job", ["../x", "a/b", "a b", "-x"])
def test_cli_rejects_path_like_job_ids(fake: FakeBackend, tmp_path: Path, job: str) -> None:
    result = runner.invoke(app, ["sam", "import", "--dest", str(tmp_path), "--", job])
    assert result.exit_code == 2 and fake.pulled == []
