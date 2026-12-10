"""`chasm runpod upload` and `ship` with a fake backend: no network, nothing uploaded."""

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
from chasm.commands import runpod as runpod_cmd
from chasm.compute import ComputeError
from chasm.compute import remote_sam as rs
from chasm.compute.runpod import backend as backend_mod
from chasm.compute.runpod.config import RunpodConfig
from chasm.compute.runpod.volume import UploadResult
from tests.test_json_contract import check_fields

runner = CliRunner()


class FakeBackend:
    def __init__(self) -> None:
        self.config = RunpodConfig(volume_id="vol", datacenter="EU-RO-1")
        self.files: list[tuple[str, str, bool]] = []
        self.dirs: list[tuple[str, str, bool]] = []
        self.existing: set[str] = set()
        self.error: ComputeError | None = None

    def upload_file(
        self, local: Path, key: str, *, force: bool = False, on_progress: Any = None
    ) -> str:
        if self.error:
            raise self.error
        self.files.append((local.name, key, force))
        size = local.stat().st_size
        if on_progress:
            on_progress(size)
        return "skipped" if key in self.existing and not force else "uploaded"

    def upload_dir(
        self,
        local_dir: Path,
        prefix: str,
        *,
        include: Callable[[Path], bool] | None = None,
        force: bool = False,
        on_progress: Any = None,
    ) -> UploadResult:
        if self.error:
            raise self.error
        self.dirs.append((local_dir.name, prefix, force))
        sizes = [p.stat().st_size for p in local_dir.rglob("*") if p.is_file()]
        if on_progress:
            on_progress(sum(sizes))
        return UploadResult(
            uploaded=len(sizes) - 1, skipped=1, bytes_uploaded=sum(sizes) - 1, bytes_skipped=1
        )

    def object_exists(self, key: str) -> bool:
        return key in self.existing


@pytest.fixture(autouse=True)
def wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runpod_cmd, "console", Console(width=300))


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    backend = FakeBackend()
    monkeypatch.setattr(backend_mod, "make_backend", lambda: backend)
    return backend


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "2017"
    (root / "sub").mkdir(parents=True)
    (root / "a.png").write_bytes(b"a" * 100)
    (root / "sub" / "b.png").write_bytes(b"b" * 50)
    (tmp_path / "one.txt").write_bytes(b"x" * 7)
    return root


# ---- upload -----------------------------------------------------------------------------


def test_upload_folder_keeps_its_name_under_the_default_prefix(
    fake: FakeBackend, tree: Path
) -> None:
    result = runner.invoke(app, ["runpod", "upload", str(tree)])
    assert result.exit_code == 0, result.output
    assert fake.dirs == [("2017", "data/2017", False)]
    assert "2 file(s), 150" in result.output  # total size shown before uploading
    assert "1 uploaded" in result.output and "1 already there" in result.output


def test_upload_custom_prefix_file_and_force(fake: FakeBackend, tree: Path) -> None:
    one = tree.parent / "one.txt"
    result = runner.invoke(app, ["runpod", "upload", str(one), str(tree), "--to", "/x"])
    assert result.exit_code == 2  # absolute prefix: refused before anything is sent
    result = runner.invoke(app, ["runpod", "upload", str(one), "--to", "stuff/", "--force"])
    assert result.exit_code == 0, result.output
    assert fake.files == [("one.txt", "stuff/one.txt", True)]


def test_upload_skipped_file_is_counted(fake: FakeBackend, tree: Path) -> None:
    fake.existing.add("data/one.txt")
    result = runner.invoke(app, ["runpod", "upload", str(tree.parent / "one.txt"), "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["data"]
    assert (data["uploaded"], data["skipped"], data["bytesSkipped"]) == (0, 1, 7)


@pytest.mark.parametrize("prefix", ["../up", "a/../b", "/abs"])
def test_upload_rejects_unsafe_prefix(fake: FakeBackend, tree: Path, prefix: str) -> None:
    result = runner.invoke(app, ["runpod", "upload", str(tree), "--to", prefix])
    assert result.exit_code == 2
    assert "unsafe volume path" in result.output
    assert fake.dirs == [] and fake.files == []


def test_upload_dry_run_touches_nothing_and_needs_no_backend(
    tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom() -> None:
        raise AssertionError("a dry run must not build a backend")

    monkeypatch.setattr(backend_mod, "make_backend", boom)
    result = runner.invoke(app, ["runpod", "upload", str(tree), "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["data"]
    assert data["dryRun"] is True and data["files"] == 2 and data["totalBytes"] == 150
    assert data["uploaded"] == 0
    assert data["sources"][0]["destination"] == "data/2017"


def test_upload_empty_folder_is_an_error(fake: FakeBackend, tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    result = runner.invoke(app, ["runpod", "upload", str(tmp_path / "empty")])
    assert result.exit_code == 1 and "Nothing to upload" in result.output


def test_upload_missing_source_is_a_usage_error(fake: FakeBackend, tmp_path: Path) -> None:
    assert runner.invoke(app, ["runpod", "upload", str(tmp_path / "nope")]).exit_code == 2


def test_upload_failure_says_rerun_continues(fake: FakeBackend, tree: Path) -> None:
    fake.error = ComputeError("Runpod S3 rejected the keys")
    result = runner.invoke(app, ["runpod", "upload", str(tree)])
    assert result.exit_code == 1
    assert "rejected the keys" in result.output and "Re-run" in result.output


# ---- ship -------------------------------------------------------------------------------


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[Path]:
    """Replace the real `uv build` with one that writes a fake wheel."""
    calls: list[Path] = []

    def build(project: Path, out_dir: Path, **_: Any) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        wheel = out_dir / "chasm_2026-0.1.0-py3-none-any.whl"
        wheel.write_bytes(b"fake wheel")
        calls.append(project)
        return wheel

    monkeypatch.setattr(rs, "build_wheel", build)
    monkeypatch.setattr(rs, "find_project_root", lambda start=None: tmp_path)
    return calls


def test_ship_uploads_once_and_prints_the_requirement(fake: FakeBackend, built: list[Path]) -> None:
    first = runner.invoke(app, ["runpod", "ship", "--json"])
    assert first.exit_code == 0, first.output
    data = json.loads(first.stdout)["data"]
    assert data["status"] == "uploaded" and data["sizeBytes"] == len(b"fake wheel")
    assert data["requirement"].startswith("chasm-2026[remote-sam] @ file:///workspace/wheels/")
    assert fake.files == [("chasm_2026-0.1.0-py3-none-any.whl", data["key"], True)]
    fake.existing.add(data["key"])
    again = json.loads(runner.invoke(app, ["runpod", "ship", "--json"]).stdout)["data"]
    assert again["status"] == "skipped" and again["sha8"] == data["sha8"]
    assert len(fake.files) == 1


def test_ship_human_output_shows_the_install_flag(fake: FakeBackend, built: list[Path]) -> None:
    result = runner.invoke(app, ["runpod", "ship"])
    assert result.exit_code == 0, result.output
    assert "--install 'chasm-2026[remote-sam] @ file:///workspace/wheels/" in result.output
    assert "CHASM_GPU_INSTALL=" in result.output


def test_ship_dry_run_builds_but_uploads_nothing(
    built: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(backend_mod, "make_backend", lambda: (_ for _ in ()).throw(AssertionError))
    result = runner.invoke(app, ["runpod", "ship", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["data"]
    assert data["dryRun"] is True and data["status"] == "dry-run" and len(built) == 1


def test_ship_build_failure_is_reported(fake: FakeBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(project: Path, out_dir: Path, **_: Any) -> Path:
        raise ComputeError("Building the wheel failed (exit 1)")

    monkeypatch.setattr(rs, "build_wheel", broken)
    monkeypatch.setattr(rs, "find_project_root", lambda start=None: Path())
    result = runner.invoke(app, ["runpod", "ship"])
    assert result.exit_code == 1 and "Building the wheel failed" in result.output
    assert fake.files == []


def test_json_shapes_match_the_contract(fake: FakeBackend, built: list[Path], tree: Path) -> None:
    up = runner.invoke(app, ["runpod", "upload", str(tree), "--json"])
    check_fields(json.loads(up.stdout)["data"], contract.CONTRACT["runpod upload"].data, "upload")
    dry = runner.invoke(app, ["runpod", "upload", str(tree), "--dry-run", "--json"])
    check_fields(json.loads(dry.stdout)["data"], contract.CONTRACT["runpod upload"].data, "upload")
    ship = runner.invoke(app, ["runpod", "ship", "--json"])
    check_fields(json.loads(ship.stdout)["data"], contract.CONTRACT["runpod ship"].data, "ship")
