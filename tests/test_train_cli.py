import json
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from chasm.cli import app
from chasm.data.sdo import SdoDataset
from tests.sdo_dataset import DAYS, build, write_dates

runner = CliRunner()


def _json(args: list[str]) -> tuple[int, dict[str, object]]:
    result = runner.invoke(app, args)
    return result.exit_code, json.loads(result.stdout)


def test_bare_group_prints_help() -> None:
    result = runner.invoke(app, ["train"])
    assert result.exit_code == 0
    assert "Usage" in result.stdout
    assert result.stderr == ""


def test_list_human(tmp_path: Path) -> None:
    build(tmp_path)
    result = runner.invoke(app, ["train", "list", "-d", str(tmp_path)])
    assert result.exit_code == 0, result.stderr
    for needle in ("971", "1112", "1407", "5/5", "train check"):
        assert needle in result.stdout


def test_list_json(tmp_path: Path) -> None:
    build(tmp_path)
    code, doc = _json(["train", "list", "--data-dir", str(tmp_path), "--json"])
    assert code == 0
    assert doc["command"] == "train list"
    rows = {r["name"]: r for r in doc["data"]["datasets"]}  # type: ignore[index]
    assert rows["1407"]["days"] == 5
    assert rows["1407"]["trainDays"] == 3  # Jan, Mar, Jun; Nov and Dec are test
    assert rows["1407"]["testDays"] == 2
    assert rows["1407"]["testPerYear"] == [{"year": 2017, "days": 1}, {"year": 2019, "days": 1}]
    assert rows["1407"]["perYear"] == [{"year": 2017, "days": 3}, {"year": 2019, "days": 2}]
    assert rows["971"]["days"] == 2
    assert rows["1112"]["complete"] == 4


def test_list_counts_incomplete_days(tmp_path: Path) -> None:
    build(tmp_path)
    SdoDataset(tmp_path).mask_path(DAYS[0]).unlink()
    _, doc = _json(["train", "list", "-d", str(tmp_path), "--json"])
    rows = {r["name"]: r for r in doc["data"]["datasets"]}  # type: ignore[index]
    assert rows["971"]["incomplete"] == 1
    assert rows["971"]["complete"] == 1
    assert rows["1407"]["incomplete"] == 1


def test_list_without_data_is_not_a_failure(tmp_path: Path) -> None:
    code, doc = _json(["train", "list", "-d", str(tmp_path / "nothing"), "--json"])
    assert code == 0
    rows = doc["data"]["datasets"]  # type: ignore[index]
    assert all(not r["available"] and r["error"] for r in rows)
    human = runner.invoke(app, ["train", "list", "-d", str(tmp_path / "nothing")])
    assert human.exit_code == 0


def test_check_ok(tmp_path: Path) -> None:
    build(tmp_path)
    result = runner.invoke(app, ["train", "check", "-d", str(tmp_path), "--dataset", "1112"])
    assert result.exit_code == 0, result.stderr
    assert "all 4 days complete" in result.stdout


def test_check_defaults_to_1112(tmp_path: Path) -> None:
    build(tmp_path)
    code, doc = _json(["train", "check", "-d", str(tmp_path), "--json"])
    assert code == 0
    assert doc["data"]["dataset"] == "1112"  # type: ignore[index]
    assert doc["data"]["ok"] is True  # type: ignore[index]


def test_check_reports_what_is_missing_and_exits_1(tmp_path: Path) -> None:
    build(tmp_path)
    sdo = SdoDataset(tmp_path)
    sdo.aia_path("2017-01-02", 94).unlink()
    sdo.aia_path("2017-01-02", 6173).unlink()
    sdo.mask_path("2017-03-05").unlink()
    result = runner.invoke(app, ["train", "check", "-d", str(tmp_path)])
    assert result.exit_code == 1
    assert "2017-01-02" in result.stdout
    assert "94,6173" in result.stdout
    assert "MISSING" in result.stdout
    assert "2 of 4 days incomplete" in result.stdout


def test_check_json_verdict_is_data_and_exit_code(tmp_path: Path) -> None:
    build(tmp_path)
    sdo = SdoDataset(tmp_path)
    sdo.aia_path("2017-01-02", 94).unlink()
    sdo.mask_path("2017-03-05").unlink()
    code, doc = _json(["train", "check", "-d", str(tmp_path), "--json"])
    assert code == 1
    data = doc["data"]
    assert data["ok"] is False  # type: ignore[index]
    assert data["missingFits"] == 1  # type: ignore[index]
    assert data["missingMasks"] == 1  # type: ignore[index]
    assert data["complete"] == 2  # type: ignore[index]
    assert data["missing"][0] == {  # type: ignore[index]
        "date": "2017-01-02",
        "wavelengths": [94],
        "mask": False,
    }


def test_check_limit_truncates_the_listing(tmp_path: Path) -> None:
    write_dates(tmp_path, "1112", [f"2017-01-{d:02d}" for d in range(1, 6)])
    result = runner.invoke(app, ["train", "check", "-d", str(tmp_path), "--limit", "2"])
    assert result.exit_code == 1
    assert "and 3 more" in result.stdout
    _, doc = _json(["train", "check", "-d", str(tmp_path), "--limit", "2", "--json"])
    assert len(doc["data"]["missing"]) == 2  # type: ignore[index]


def test_check_missing_dates_file_fails_on_stderr(tmp_path: Path) -> None:
    result = runner.invoke(app, ["train", "check", "-d", str(tmp_path)])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "Cannot read" in result.stderr


def test_check_malformed_dates_file_does_not_echo_contents(tmp_path: Path) -> None:
    (tmp_path / "chasm_swpc_1112_dates.txt").write_text("[/oops] \x1b[2J\n", encoding="utf-8")
    result = runner.invoke(app, ["train", "check", "-d", str(tmp_path)])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "line 1" in result.stderr
    assert "\x1b" not in result.stderr
    assert "oops" not in result.stderr


def test_unknown_dataset_is_a_usage_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["train", "check", "--dataset", "5", "-d", str(tmp_path)])
    assert result.exit_code == 2
    assert result.stdout == ""


def test_dates_with_crlf_work_end_to_end(tmp_path: Path) -> None:
    build(tmp_path)
    write_dates(tmp_path, "971", DAYS[:2], eol="\r\n")
    result = runner.invoke(app, ["train", "check", "-d", str(tmp_path), "--dataset", "971"])
    assert result.exit_code == 0, result.stderr


def test_base_cli_does_not_import_astropy() -> None:
    import subprocess

    code = (
        "import sys; from chasm.cli import app; "
        "from typer.testing import CliRunner; "
        "CliRunner().invoke(app, ['train', 'list', '-d', 'nowhere']); "
        "sys.exit(1 if 'astropy' in sys.modules else 0)"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], check=False)
    assert done.returncode == 0


def test_schema_lists_the_train_commands() -> None:
    result = runner.invoke(app, ["schema", "train"])
    assert result.exit_code == 0
    names = set(json.loads(result.stdout)["data"]["commands"])
    assert names == {
        "train list",
        "train check",
        "train eval",
        "train predict",
        "train run",
        "train import",
    }


@pytest.mark.parametrize("sub", ["list", "check", "eval"])
def test_help_is_clean(sub: str) -> None:
    result = runner.invoke(app, ["train", sub, "--help"])
    assert result.exit_code == 0
    assert "\x1b" not in result.stdout


# ------------------------------------------------------------------------------- train eval

from tests import eval_dataset  # noqa: E402
from tests.test_json_contract import check_fields  # noqa: E402


def _eval_json(args: list[str]) -> tuple[int, dict[str, Any], str]:
    result = runner.invoke(app, ["train", "eval", *args, "--json"])
    doc = json.loads(result.stdout) if result.stdout.strip() else {}
    return result.exit_code, doc.get("data", {}), result.stderr


@pytest.fixture
def eval_root(tmp_path: Path) -> Path:
    pytest.importorskip("astropy")
    root = tmp_path / "data"
    eval_dataset.build(root)
    return root


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    pytest.importorskip("torch")
    from tests.train_helpers import tiny_model, write_old_style_model

    return write_old_style_model(tmp_path / "CHASM_SWPC_1112_model.pt", tiny_model())


def test_schema_lists_eval() -> None:
    result = runner.invoke(app, ["schema", "train", "eval"])
    assert result.exit_code == 0
    entry = json.loads(result.stdout)["data"]["commands"]["train eval"]
    flags = {f["name"] for f in entry["flags"]}
    assert {"--model", "--predictions", "--threshold", "--compare-predictions", "--limit"} <= flags


def test_eval_model_json_matches_the_contract(eval_root: Path, model_path: Path) -> None:
    from chasm.contract import CONTRACT

    code, data, stderr = _eval_json(["--model", str(model_path), "-d", str(eval_root)])
    assert code == 0, stderr
    check_fields(data, CONTRACT["train eval"].data, "train eval")
    assert data["dataset"] == "1112" and data["split"] == "test"
    assert data["evaluatedDays"] == 2 and data["skipped"] == [] and data["ok"] is True
    assert data["source"]["kind"] == "model" and data["source"]["device"] == "cpu"
    assert {r["region"] for r in data["results"]} == {"full", "band"}
    assert all(r["threshold"] == 0.5 and r["thresholdKind"] == "fixed" for r in data["results"])
    assert data["cubes"] == {"fromCache": 0, "fromFits": 2}
    counts = data["results"][0]["counts"]
    assert sum(counts.values()) == 2 * 512 * 512


def test_eval_human_output(eval_root: Path, model_path: Path) -> None:
    result = runner.invoke(app, ["train", "eval", "-m", str(model_path), "-d", str(eval_root)])
    assert result.exit_code == 0, result.stderr
    for needle in ("full", "band", "0.5000", "TSS", "IoU"):
        assert needle in result.stdout
    assert result.stderr == ""


def test_eval_compare_predictions_agrees_with_itself(
    eval_root: Path, model_path: Path, tmp_path: Path
) -> None:
    from chasm.train import compat, evaluate
    from chasm.train.predict import ModelPredictor

    source = evaluate.DaySource(
        eval_root, predict=ModelPredictor(compat.load_published_model(model_path))
    )
    folder = tmp_path / "preds"
    folder.mkdir()
    import numpy as np

    for day in eval_dataset.TEST:
        np.save(folder / f"{day}.npy", source.probabilities(day))
    code, data, stderr = _eval_json(
        ["-m", str(model_path), "-d", str(eval_root), "--compare-predictions", str(folder)]
    )
    assert code == 0, stderr
    comp = data["comparison"]
    assert comp["days"] == 2 and comp["agreement"] == 1.0
    assert comp["maxAbsDiff"] < 1e-6


def test_eval_uses_cached_cubes_when_present(
    eval_root: Path, model_path: Path, tmp_path: Path
) -> None:
    from chasm.data.sdo import SdoDataset
    from chasm.train import evaluate

    cubes = tmp_path / "cubes"
    day = eval_dataset.TEST[0]
    cube = evaluate.DaySource(eval_root, predictions_dir=tmp_path).cube(day)
    cubes.mkdir()
    import numpy as np

    np.save(cubes / f"{day}.npy", cube.astype(np.float16))
    assert SdoDataset(eval_root).aia_path(day, 94).is_file()
    code, data, _ = _eval_json(
        ["-m", str(model_path), "-d", str(eval_root), "--cubes-dir", str(cubes)]
    )
    assert code == 0
    assert data["cubes"] == {"fromCache": 1, "fromFits": 1}


def test_eval_predictions_perfect_and_inverted(eval_root: Path, tmp_path: Path) -> None:
    good, bad = tmp_path / "good", tmp_path / "bad"
    eval_dataset.write_predictions(good, eval_root, eval_dataset.TEST, perfect=True)
    eval_dataset.write_predictions(bad, eval_root, eval_dataset.TEST, perfect=False)
    _, data, _ = _eval_json(["--predictions", str(good), "-d", str(eval_root)])
    full = next(r for r in data["results"] if r["region"] == "full")
    assert (full["accuracy"], full["tss"], full["iou"]) == (1.0, 1.0, 1.0)
    assert data["source"] == {
        "kind": "predictions",
        "path": str(good),
        "device": None,
        "modelKind": None,
    }
    _, data, _ = _eval_json(["--predictions", str(bad), "-d", str(eval_root)])
    full = next(r for r in data["results"] if r["region"] == "full")
    assert full["tss"] == -1.0 and full["iou"] == 0.0


def test_eval_metrics_paper_uses_the_zero_filled_per_day_mean(
    eval_root: Path, tmp_path: Path
) -> None:
    good = tmp_path / "good"
    eval_dataset.write_predictions(good, eval_root, eval_dataset.TEST, perfect=True)
    _, pooled, _ = _eval_json(["--predictions", str(good), "-d", str(eval_root)])
    code, paper, stderr = _eval_json(
        ["--predictions", str(good), "-d", str(eval_root), "--metrics", "paper"]
    )
    assert code == 0, stderr
    assert pooled["metrics"] == "pooled" and paper["metrics"] == "paper"
    for row in paper["results"]:
        assert row["accuracy"] == row["perDayZeroFilled"]["accuracy"]
        assert row["tss"] == row["perDayZeroFilled"]["tss"]
        assert row["pooled"]["tss"] == 1.0  # both ways are always reported
    assert pooled["results"][0]["perDayZeroFilled"] == paper["results"][0]["perDayZeroFilled"]


def test_eval_flips_the_published_mask_to_the_map_orientation(
    eval_root: Path, tmp_path: Path
) -> None:
    """A prediction in map orientation (row 0 = south) must score perfectly: the mask file is
    north-up, so only the flipped one lines up (guards the orientation finding)."""
    import numpy as np

    folder = tmp_path / "p"
    folder.mkdir()
    for day in eval_dataset.TEST:
        mask = np.load(SdoDataset(eval_root).mask_path(day))
        np.save(folder / f"{day}.npy", np.flipud(mask).astype(np.float32))
    _, data, _ = _eval_json(["--predictions", str(folder), "-d", str(eval_root)])
    assert next(r for r in data["results"] if r["region"] == "full")["iou"] == 1.0


def test_eval_optimize_threshold_scores_both_thresholds(eval_root: Path, tmp_path: Path) -> None:
    import numpy as np

    folder = tmp_path / "p"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for day in [*eval_dataset.TRAIN, *eval_dataset.TEST]:
        label = SdoDataset(eval_root).read_label(day)
        noise = rng.uniform(0.0, 0.8, label.shape)
        np.save(folder / f"{day}.npy", np.where(label, 0.6 + 0.4 * noise, 0.5 * noise))
    code, data, stderr = _eval_json(
        ["--predictions", str(folder), "-d", str(eval_root), "--threshold", "optimize"]
    )
    assert code == 0, stderr
    assert data["thresholdMode"] == "optimize"
    assert data["optimization"]["trainDays"] == 2 and data["optimization"]["skippedDays"] == 0
    kinds = [(r["region"], r["thresholdKind"]) for r in data["results"]]
    assert kinds == [
        ("full", "fixed"),
        ("full", "optimized"),
        ("band", "fixed"),
        ("band", "optimized"),
    ]
    opt = next(r for r in data["results"] if r["thresholdKind"] == "optimized")
    assert 0.5 <= opt["threshold"] <= 0.65  # between the classes, found on the train days


def test_eval_limit_spreads_over_the_split(eval_root: Path, tmp_path: Path) -> None:
    folder = tmp_path / "p"
    eval_dataset.write_predictions(folder, eval_root, eval_dataset.TEST, perfect=True)
    _, data, _ = _eval_json(["--predictions", str(folder), "-d", str(eval_root), "--limit", "1"])
    assert data["requestedDays"] == 1 and data["evaluatedDays"] == 1


def test_eval_skips_raw_maps_and_exits_1_unless_allowed(tmp_path: Path) -> None:
    pytest.importorskip("astropy")
    root = tmp_path / "data"
    days = eval_dataset.build(root, with_raw_day=True)
    folder = tmp_path / "p"
    eval_dataset.write_predictions(
        folder, root, [d for d in days if d != eval_dataset.RAW_DAY], perfect=True
    )
    # saved predictions exist for every day but the raw one: still readable, nothing skipped
    eval_dataset.write_predictions(folder, root, [eval_dataset.RAW_DAY], perfect=True)
    code, data, _ = _eval_json(["--predictions", str(folder), "-d", str(root)])
    assert code == 0 and data["skipped"] == []
    pytest.importorskip("torch")
    from tests.train_helpers import tiny_model, write_old_style_model

    model = write_old_style_model(tmp_path / "m.pt", tiny_model())
    code, data, stderr = _eval_json(["-m", str(model), "-d", str(root)])
    assert code == 1
    assert data["ok"] is False and data["evaluatedDays"] == 2
    assert [s["date"] for s in data["skipped"]] == [eval_dataset.RAW_DAY]
    assert "not a preprocessed 512x512" in data["skipped"][0]["reason"]
    assert "not scored" in stderr
    code, data, _ = _eval_json(["-m", str(model), "-d", str(root), "--allow-skipped"])
    assert code == 0 and data["ok"] is False


def test_eval_without_any_readable_day_fails_without_results(tmp_path: Path) -> None:
    pytest.importorskip("astropy")
    root = tmp_path / "data"
    eval_dataset.build(root)
    result = runner.invoke(
        app, ["train", "eval", "--predictions", str(tmp_path / "none"), "-d", str(root)]
    )
    assert result.exit_code == 1
    assert "IoU" not in result.stdout  # no results table
    assert "No day could be scored" in result.stderr


@pytest.mark.parametrize(
    "args",
    [
        [],  # neither source
        ["--model", "m.pt", "--predictions", "p"],  # both
        ["--predictions", "p", "--threshold", "1.5"],
        ["--predictions", "p", "--threshold", "high"],
        ["--predictions", "p", "--compare-predictions", "q"],  # needs a model
        ["--predictions", "p", "--band", "wide"],
        ["--predictions", "p", "--limit", "0"],
    ],
)
def test_eval_usage_errors_exit_2_with_empty_stdout(args: list[str]) -> None:
    result = runner.invoke(app, ["train", "eval", *args])
    assert result.exit_code == 2
    assert result.stdout == ""


def test_eval_bad_model_file_is_a_clean_error(eval_root: Path, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    (tmp_path / "bad.pt").write_bytes(b"junk")
    result = runner.invoke(
        app, ["train", "eval", "-m", str(tmp_path / "bad.pt"), "-d", str(eval_root)]
    )
    assert result.exit_code == 1
    assert result.stdout == "" and "zip" in result.stderr


def test_eval_reports_missing_ml_dependencies(
    eval_root: Path, model_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    import chasm.train

    real = builtins.__import__

    def fake(name: str, *a: Any, **k: Any) -> Any:
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return real(name, *a, **k)

    for mod in ("compat", "predict", "model"):
        monkeypatch.delitem(sys.modules, f"chasm.train.{mod}", raising=False)
        monkeypatch.delattr(chasm.train, mod, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake)
    result = runner.invoke(app, ["train", "eval", "-m", str(model_path), "-d", str(eval_root)])
    assert result.exit_code == 1
    assert "Missing dependencies (torch)" in result.stderr and "--extra ml" in result.stderr
    assert result.stdout == ""
