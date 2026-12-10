import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from chasm import contract
from chasm.cli import app
from chasm.data.sdo import SdoDataset
from chasm.train.params import TrainParams
from tests.test_json_contract import check_fields
from tests.train_data import build, write_dates, write_fits_day, write_mask

runner = CliRunner()


def tiny_params(max_resolution: int, seed: int | None, legacy: bool) -> TrainParams:
    return TrainParams(
        dims=(8, 6),
        convs=(2, 2),
        max_resolution=16,
        batch_base=4,
        epochs_base=16,
        epochs_cap=1,
        seed=seed,
        legacy_param_group_lr=legacy,
    )


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    monkeypatch.setattr("chasm.commands.train._make_params", tiny_params)


@pytest.fixture
def world(tmp_path: Path) -> dict[str, Path]:
    root, cubes = tmp_path / "data", tmp_path / "cubes"
    build(root, cubes)
    return {"root": root, "cubes": cubes, "out": tmp_path / "out"}


def run(w: dict[str, Path], *args: str, json_out: bool = True) -> Any:
    cmd = [
        "train",
        "run",
        "-d",
        str(w["root"]),
        "--cubes-dir",
        str(w["cubes"]),
        "--out",
        str(w["out"]),
        *args,
    ]
    return runner.invoke(app, [*cmd, "--json"] if json_out else cmd)


def data_of(result: Any) -> dict[str, Any]:
    doc = json.loads(result.stdout)
    assert doc["command"] == "train run"
    return doc["data"]  # type: ignore[no-any-return]


def snapshot(*roots: Path) -> list[str]:
    return sorted(str(p) for r in roots if r.exists() for p in r.rglob("*"))


def test_dry_run_prints_the_paper_schedule_and_writes_nothing(world: dict[str, Path]) -> None:
    before = snapshot(world["root"], world["cubes"])
    res = run(world, "--dry-run", "--limit", "4")
    assert res.exit_code == 0, res.output
    d = data_of(res)
    check_fields(d, contract.CONTRACT["train run"].data, "train run")
    assert d["dryRun"] is True and not world["out"].exists()
    assert snapshot(world["root"], world["cubes"]) == before
    assert len(d["stages"]) == 13
    s = d["stages"]
    assert [x["batch"] for x in s[::2]] == [64, 32, 16, 8, 4, 2, 1]
    assert [x["epochs"] for x in s[::2]] == [100, 100, 100, 80, 40, 20, 10]
    assert [(x["resolution"], x["fade"]) for x in s[:3]] == [(8, False), (16, True), (16, False)]
    assert d["days"]["used"] == 4 and d["estimatedMemoryBytes"] > 0
    assert d["seed"] is None and d["seedFixed"] is False


def test_dry_run_max_resolution_and_human_output(world: dict[str, Path]) -> None:
    d = data_of(run(world, "--dry-run", "--max-resolution", "64"))
    assert [x["resolution"] for x in d["stages"]][-1] == 64 and len(d["stages"]) == 7
    assert d["days"]["used"] == 4  # the train split (Jan-Oct) of the six days
    res = run(world, "--dry-run", "--max-resolution", "32", json_out=False)
    assert res.exit_code == 0 and "Dry run: nothing was written" in res.output
    assert "fade-in" in res.output and "iterations" in res.output


def test_bad_max_resolution_is_a_usage_error(world: dict[str, Path]) -> None:
    res = run(world, "--dry-run", "--max-resolution", "48")
    assert res.exit_code == 2


def test_raw_days_are_skipped_and_the_overlay_brings_them_back(tmp_path: Path) -> None:
    root, overlay = tmp_path / "data", tmp_path / "conv"
    days = ["2017-01-02", "2017-02-03", "2017-03-05"]
    for d in days:
        write_mask(root, d)
    write_dates(root, "1407", days)
    write_fits_day(root, days[0])
    write_fits_day(root, days[1], size=1024)  # raw
    write_fits_day(root, days[2], size=1024)  # raw
    base = ["train", "run", "-d", str(root), "--cubes-dir", str(tmp_path / "none"), "--dataset"]
    first = runner.invoke(app, [*base, "1407", "--out", str(tmp_path / "o"), "--dry-run", "--json"])
    d = json.loads(first.stdout)["data"]
    assert d["days"]["used"] == 1 and d["days"]["skippedByReason"]["raw"] == 2
    assert [x["date"] for x in d["days"]["skippedDays"]] == days[1:]
    write_fits_day(overlay, days[1])
    args = [*base, "1407", "--out", str(tmp_path / "o"), "--dry-run", "--json"]
    second = runner.invoke(app, [*args, "--extra-aia-dir", str(overlay)])
    d = json.loads(second.stdout)["data"]
    assert d["days"]["used"] == 2 and d["days"]["skippedByReason"]["raw"] == 1
    # check/list accept the overlay too
    chk = runner.invoke(
        app,
        ["train", "check", "-d", str(root), "--dataset", "1407", "--extra-aia-dir", str(overlay)],
    )
    assert "--extra-aia-dir" not in chk.output and chk.exit_code in (0, 1)
    assert SdoDataset(root, [overlay]).aia_path(days[1], 94).is_relative_to(overlay)


def test_run_needs_confirmation_without_yes(world: dict[str, Path], tiny: None) -> None:
    res = run(world, json_out=False)
    assert res.exit_code == 1 and not world["out"].exists()


def test_tiny_run_then_resume_and_eval_of_our_checkpoint(
    world: dict[str, Path], tiny: None
) -> None:
    res = run(world, "--yes", "--seed", "5")
    assert res.exit_code == 0, res.output
    d = data_of(res)
    check_fields(d, contract.CONTRACT["train run"].data, "train run")
    assert d["dryRun"] is False and d["seed"] == 5 and d["seedFixed"] is True
    assert d["days"]["used"] == 4 and len(d["stages"]) == 3
    assert all(s["seconds"] is not None and s["lastLoss"] is not None for s in d["stages"])
    assert Path(d["finalModel"]).is_file() and Path(d["runFile"]).is_file()
    assert d["cubes"]["fromCache"] > 0
    info = json.loads(Path(d["runFile"]).read_text())
    assert info["seed"] == 5 and info["run"]["dataset"] == "1112"

    again = run(world, "--yes")  # a finished run must not be overwritten
    assert again.exit_code == 1
    resumed = run(world, "--yes", "--seed", "5", "--resume")
    assert resumed.exit_code == 0 and data_of(resumed)["resumedFromStage"] == 2

    # evaluate the produced checkpoint: it needs maps (header values) for the test days
    for day in ("2017-11-20", "2017-12-01"):
        write_fits_day(world["root"], day)
    ev = runner.invoke(
        app,
        [
            "train",
            "eval",
            "--model",
            d["finalModel"],
            "--dataset",
            "1112",
            "-d",
            str(world["root"]),
            "--cubes-dir",
            str(world["cubes"]),
            "--device",
            "cpu",
            "--json",
        ],
    )
    assert ev.exit_code == 0, ev.output
    ed = json.loads(ev.stdout)["data"]
    check_fields(ed, contract.CONTRACT["train eval"].data, "train eval")
    assert ed["source"]["modelKind"] == "checkpoint" and ed["evaluatedDays"] == 2


def test_unseeded_cli_run_records_the_drawn_seed(world: dict[str, Path], tiny: None) -> None:
    d = data_of(run(world, "--yes"))
    assert isinstance(d["seed"], int) and d["seedFixed"] is False
    assert json.loads(Path(d["runFile"]).read_text())["seed"] == d["seed"]


def test_no_usable_day_fails(tmp_path: Path, tiny: None) -> None:
    root = tmp_path / "data"
    root.mkdir()
    write_dates(root, "1112", ["2017-01-02"])
    res = runner.invoke(
        app, ["train", "run", "-d", str(root), "--out", str(tmp_path / "o"), "--yes", "--json"]
    )
    assert res.exit_code == 1 and not (tmp_path / "o").exists()
