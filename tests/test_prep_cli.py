"""`chasm prep masks|sdo` with synthetic data: envelope, dry run, skips, failures, exit codes."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

pytest.importorskip("cv2")
pytest.importorskip("astropy")

from chasm.cli import app
from chasm.data.npz import load_npy
from tests import prep_dataset as pd
from tests.sdo_dataset import build, write_dates, write_day

runner = CliRunner()
SEG = pd.rect((100, 130), (240, 280))


def _dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Three days: 01-02 and 03-05 annotated, 06-10 has a drawing but no annotation."""
    drawings, sel = tmp_path / "drawings", tmp_path / "tool_selections"
    for date in ("2017-01-02", "2017-03-05", "2019-06-10"):
        drawing = pd.write_drawing(drawings, date)
        if date != "2019-06-10":
            pd.write_annotation(sel, drawing, pd.annotation(SEG))
    return drawings, sel


def _args(tmp_path: Path, *extra: str) -> list[str]:
    drawings, sel = tmp_path / "drawings", tmp_path / "tool_selections"
    return ["prep", "masks", str(drawings), "-s", str(sel), "-o", str(tmp_path / "out"), *extra]


def _json(args: list[str]) -> tuple[int, dict[str, Any]]:
    result = runner.invoke(app, args)
    return result.exit_code, json.loads(result.stdout)


def test_bare_group_prints_help() -> None:
    result = runner.invoke(app, ["prep"])
    assert result.exit_code == 0
    assert "masks" in result.stdout and "sdo" in result.stdout
    assert result.stderr == ""


def test_masks_json_envelope_and_files(tmp_path: Path) -> None:
    _dataset(tmp_path)
    code, doc = _json(_args(tmp_path, "--json"))
    assert code == 0
    assert doc["schemaVersion"] == 1 and doc["command"] == "prep masks"
    data = doc["data"]
    assert (data["found"], data["done"], data["failed"], data["unannotated"]) == (3, 2, 0, 1)
    assert data["skipped"] == 0 and data["dryRun"] is False and data["zenodoLayout"] is False
    out = tmp_path / "out"
    assert sorted(p.name for p in out.iterdir()) == ["2017-01-02.npy", "2017-03-05.npy"]
    arr = load_npy(out / "2017-01-02.npy")
    assert arr.shape == (512, 512) and arr.dtype == np.uint8 and arr.sum() > 1000
    assert doc["nextSteps"]


def test_masks_dry_run_writes_nothing(tmp_path: Path) -> None:
    _dataset(tmp_path)
    code, doc = _json(_args(tmp_path, "--dry-run", "--json"))
    assert code == 0
    assert doc["data"]["toProcess"] == 2 and doc["data"]["done"] == 0
    assert [p["date"] for p in doc["data"]["plan"]] == ["2017-01-02", "2017-03-05"]
    assert not (tmp_path / "out").exists()
    human = runner.invoke(app, _args(tmp_path, "--dry-run"))
    assert human.exit_code == 0 and "2017-01-02" in human.stdout
    assert not (tmp_path / "out").exists()


def test_masks_skip_existing_and_force(tmp_path: Path) -> None:
    _dataset(tmp_path)
    assert runner.invoke(app, _args(tmp_path)).exit_code == 0
    target = tmp_path / "out" / "2017-01-02.npy"
    target.write_bytes(b"sentinel")
    _, doc = _json(_args(tmp_path, "--json"))
    assert doc["data"]["skipped"] == 2 and doc["data"]["toProcess"] == 0
    assert target.read_bytes() == b"sentinel"
    _, doc = _json(_args(tmp_path, "--force", "--json"))
    assert doc["data"]["done"] == 2
    assert target.read_bytes() != b"sentinel"


def test_masks_zenodo_layout(tmp_path: Path) -> None:
    _dataset(tmp_path)
    assert runner.invoke(app, _args(tmp_path, "--zenodo-layout", "--limit", "1")).exit_code == 0
    files = list((tmp_path / "out").iterdir())
    assert len(files) == 1
    arr = load_npy(files[0])
    assert arr.shape == (512, 512, 1) and arr.dtype == np.int16


def test_masks_one_failure_does_not_abort(tmp_path: Path) -> None:
    drawings, sel = _dataset(tmp_path)
    bad = next(drawings.glob("2017/*0305*"))
    pd.write_annotation(sel, bad, pd.annotation(np.ones((10, 10), dtype=bool)))
    result = runner.invoke(app, _args(tmp_path, "--json"))
    assert result.exit_code == 1
    doc = json.loads(result.stdout)
    assert doc["data"]["done"] == 1 and doc["data"]["failed"] == 1
    assert doc["data"]["failures"][0]["date"] == "2017-03-05"
    assert "annotation is" in doc["data"]["failures"][0]["error"]
    assert "2017-03-05" in result.stderr
    assert (tmp_path / "out" / "2017-01-02.npy").is_file()
    assert not (tmp_path / "out" / "2017-03-05.npy").exists()
    assert not list((tmp_path / "out").glob("*.part"))


def test_masks_year_dates_and_limit_filters(tmp_path: Path) -> None:
    _dataset(tmp_path)
    _, doc = _json(_args(tmp_path, "--year", "2017", "--dry-run", "--json"))
    assert doc["data"]["found"] == 2
    dates_file = tmp_path / "days.txt"
    dates_file.write_text("2017-03-05\n", encoding="utf-8")
    _, doc = _json(_args(tmp_path, "--dates", str(dates_file), "--dry-run", "--json"))
    assert [p["date"] for p in doc["data"]["plan"]] == ["2017-03-05"]
    _, doc = _json(_args(tmp_path, "--limit", "1", "--dry-run", "--json"))
    assert doc["data"]["toProcess"] == 1


def test_masks_dataset_name_uses_data_dir(tmp_path: Path) -> None:
    _dataset(tmp_path)
    write_dates(tmp_path / "data", "1112", ["2017-01-02"])
    _, doc = _json(_args(tmp_path, "--dates", "1112", "-d", str(tmp_path / "data"), "--json"))
    assert doc["data"]["done"] == 1
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["2017-01-02.npy"]


def test_masks_bad_dates_is_a_usage_error(tmp_path: Path) -> None:
    _dataset(tmp_path)
    result = runner.invoke(app, _args(tmp_path, "--dates", str(tmp_path / "nope.txt"), "--json"))
    assert result.exit_code == 2
    assert result.stdout == "" and "Cannot read" in result.stderr


def test_masks_reports_days_with_two_drawings(tmp_path: Path) -> None:
    drawings, _ = _dataset(tmp_path)
    pd.write_drawing(drawings, "2017-01-02", time="1500")
    _, doc = _json(_args(tmp_path, "--dry-run", "--json"))
    assert doc["data"]["found"] == 3
    dup = doc["data"]["duplicateDates"]
    assert [d["date"] for d in dup] == ["2017-01-02"] and len(dup[0]["drawings"]) == 2
    assert doc["data"]["plan"][0]["drawing"].endswith("0330.png")


def test_masks_exclude_flagged(tmp_path: Path) -> None:
    drawings, sel = _dataset(tmp_path)
    drawing = next(drawings.glob("2017/*0102*"))
    pd.write_annotation(sel, drawing, pd.annotation(SEG, flagged=(True,)))
    assert runner.invoke(app, _args(tmp_path, "--exclude-flagged", "--year", "2017")).exit_code == 0
    arr = load_npy(tmp_path / "out" / "2017-01-02.npy")
    assert arr.sum() == 0  # the only selection was flagged
    _, doc = _json(_args(tmp_path, "--exclude-flagged", "--dry-run", "--json"))
    assert doc["data"]["includeFlagged"] is False


# --------------------------------------------------------------------------------------- sdo


def _cubes(root: Path) -> Path:
    """Cubes go next to the data root: chasm never writes inside it."""
    return root.parent / f"{root.name}-cubes"


def _sdo_args(root: Path, *extra: str) -> list[str]:
    return ["prep", "sdo", str(root), "-o", str(_cubes(root)), *extra]


def test_sdo_converts_cubes(tmp_path: Path) -> None:
    days = build(tmp_path)
    code, doc = _json(_sdo_args(tmp_path, "--dates", "971", "--json"))
    assert code == 0 and doc["command"] == "prep sdo"
    assert doc["data"]["found"] == 2 and doc["data"]["done"] == 2
    cube = load_npy(_cubes(tmp_path) / f"{days[0]}.npy")
    assert cube.shape == (8, 8, 8) and cube.dtype == np.float16
    assert np.isfinite(cube).all() and cube.min() >= -1 and cube.max() <= 1
    assert not list(_cubes(tmp_path).glob("*.part"))


def test_sdo_dry_run_skip_force_and_limit(tmp_path: Path) -> None:
    build(tmp_path)
    _, doc = _json(_sdo_args(tmp_path, "--dry-run", "--json"))  # default dates: 1407
    assert doc["data"]["found"] == 5 and len(doc["data"]["plan"]) == 5
    assert not _cubes(tmp_path).exists()
    _, doc = _json(_sdo_args(tmp_path, "--limit", "2", "--json"))
    assert doc["data"]["done"] == 2
    _, doc = _json(_sdo_args(tmp_path, "--json"))
    assert doc["data"]["skipped"] == 2 and doc["data"]["done"] == 3
    target = next(_cubes(tmp_path).iterdir())
    target.write_bytes(b"x")
    _json(_sdo_args(tmp_path, "--json"))
    assert target.read_bytes() == b"x"
    _, doc = _json(_sdo_args(tmp_path, "--force", "--year", "2017", "--json"))
    assert doc["data"]["found"] == 3 and doc["data"]["done"] == 3


def test_sdo_missing_map_fails_that_day_only(tmp_path: Path) -> None:
    root = tmp_path
    write_day(root, "2017-01-02")
    write_day(root, "2017-01-03", skip=(171,))
    write_dates(root, "1407", ["2017-01-02", "2017-01-03"])
    result = runner.invoke(app, _sdo_args(root, "--json"))
    assert result.exit_code == 1
    doc = json.loads(result.stdout)
    assert doc["data"]["done"] == 1 and doc["data"]["failed"] == 1
    assert "missing 2017-01-03.fits" in doc["data"]["failures"][0]["error"]
    assert (_cubes(root) / "2017-01-02.npy").is_file()
    assert not (_cubes(root) / "2017-01-03.npy").exists()


def test_sdo_raw_needs_the_aia_folder(tmp_path: Path) -> None:
    result = runner.invoke(app, ["prep", "sdo", str(tmp_path), "--raw", "--json"])
    assert result.exit_code == 2
    assert result.stdout == ""
    assert "is not a directory" in result.stderr


def test_sdo_without_a_dates_file_is_a_usage_error(tmp_path: Path) -> None:
    result = runner.invoke(app, _sdo_args(tmp_path, "--json"))
    assert result.exit_code == 2 and result.stdout == ""
    assert "--dates" in result.stderr
    assert runner.invoke(app, ["prep", "sdo", str(tmp_path / "missing")]).exit_code == 2


def test_prep_commands_are_in_the_schema() -> None:
    result = runner.invoke(app, ["schema", "prep"])
    assert result.exit_code == 0
    commands = json.loads(result.stdout)["data"]["commands"]
    assert set(commands) == {"prep masks", "prep sdo", "prep dates"}
    flags = {f["name"] for f in commands["prep masks"]["flags"]}
    assert {"--zenodo-layout", "--dry-run", "--force", "--exclude-flagged", "--json"} <= flags
