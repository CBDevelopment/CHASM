"""`chasm train predict` and `chasm.train.predict`: one probability map per day, scored the same."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from chasm.cli import app
from chasm.contract import CONTRACT
from chasm.data.sdo import SdoDataset
from tests import eval_dataset
from tests.test_json_contract import check_fields

pytest.importorskip("astropy")
pytest.importorskip("torch")

from chasm.train import compat, evaluate
from chasm.train.predict import ModelPredictor, predict_days
from tests.train_helpers import tiny_model, write_old_style_model

runner = CliRunner()


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    eval_dataset.build(root)
    return root


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    return write_old_style_model(tmp_path / "CHASM_SWPC_1112_model.pt", tiny_model())


def _predict(args: list[str]) -> tuple[int, dict[str, Any], str]:
    result = runner.invoke(app, ["train", "predict", *args, "--json"])
    doc = json.loads(result.stdout) if result.stdout.strip() else {}
    return result.exit_code, doc.get("data", {}), result.stderr


def _eval(args: list[str]) -> dict[str, Any]:
    result = runner.invoke(app, ["train", "eval", *args, "--json"])
    assert result.exit_code == 0, result.stderr
    data: dict[str, Any] = json.loads(result.stdout)["data"]
    return data


def test_writes_one_float32_map_per_day_and_matches_the_contract(
    root: Path, model_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "pred"
    code, data, stderr = _predict(["-m", str(model_path), "-d", str(root), "-o", str(out)])
    assert code == 0, stderr
    check_fields(data, CONTRACT["train predict"].data, "train predict")
    assert data["written"] == 2 and data["usedDays"] == 2 and data["skipped"] == []
    assert data["model"]["modelKind"] == "published" and data["ok"] is True
    assert sorted(p.name for p in out.glob("*")) == [f"{d}.npy" for d in eval_dataset.TEST]
    for day in eval_dataset.TEST:
        arr = np.load(out / f"{day}.npy")
        assert arr.shape == (512, 512) and arr.dtype == np.float32
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0


def test_maps_are_the_models_own_probabilities(
    root: Path, model_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "pred"
    assert _predict(["-m", str(model_path), "-d", str(root), "-o", str(out)])[0] == 0
    predictor = ModelPredictor(compat.load_published_model(model_path))
    source = evaluate.DaySource(root, predict=predictor)
    for day in eval_dataset.TEST:
        np.testing.assert_allclose(
            np.load(out / f"{day}.npy"), source.probabilities(day), atol=1e-5
        )


def test_eval_of_saved_maps_equals_eval_of_the_model(
    root: Path, model_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "pred"
    assert _predict(["-m", str(model_path), "-d", str(root), "-o", str(out)])[0] == 0
    via_model = _eval(["--model", str(model_path), "-d", str(root)])
    via_files = _eval(["--predictions", str(out), "-d", str(root)])
    assert via_model["evaluatedDays"] == via_files["evaluatedDays"] == 2
    assert via_model["results"] == via_files["results"]
    # also at an optimized threshold and with the authors' search
    a = _eval(
        [
            "--model",
            str(model_path),
            "-d",
            str(root),
            "--threshold",
            "search",
            "--search-months",
            "11,12",
        ]
    )
    b = _eval(
        [
            "--predictions",
            str(out),
            "-d",
            str(root),
            "--threshold",
            "search",
            "--search-months",
            "11,12",
        ]
    )
    assert a["results"] == b["results"] and a["search"] == b["search"]


def test_orientation_is_the_fits_orientation_of_the_label(tmp_path: Path) -> None:
    """A model that outputs the label itself scores perfectly: the maps are not flipped."""
    root = tmp_path / "data"
    eval_dataset.build(root)

    class FromLabel:
        def __init__(self, ds: SdoDataset) -> None:
            self.ds = ds
            self.day = ""

        def predict_batch(self, cubes: Any) -> list[Any]:
            return [self.ds.read_label(self.day).astype(np.float32) for _ in cubes]

    pred = FromLabel(SdoDataset(root))
    out = tmp_path / "pred"
    source = evaluate.DaySource(root, predict=lambda c: c[0])
    for day in eval_dataset.TEST:
        pred.day = day
        predict_days(source.cube, pred, [day], out, batch_size=1)
    data = _eval(["--predictions", str(out), "-d", str(root)])
    assert data["results"][0]["accuracy"] == 1.0 and data["results"][0]["iou"] == 1.0


def test_existing_maps_are_kept_and_force_recomputes(
    root: Path, model_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "pred"
    args = ["-m", str(model_path), "-d", str(root), "-o", str(out)]
    assert _predict(args)[0] == 0
    first = (out / f"{eval_dataset.TEST[0]}.npy").stat().st_mtime_ns
    code, data, _ = _predict(args)
    assert code == 0 and data["written"] == 0 and data["existing"] == 2
    assert (out / f"{eval_dataset.TEST[0]}.npy").stat().st_mtime_ns == first
    code, data, _ = _predict([*args, "--force"])
    assert code == 0 and data["written"] == 2 and data["existing"] == 0


def test_raw_day_is_listed_and_exits_1_unless_allowed(tmp_path: Path, model_path: Path) -> None:
    root = tmp_path / "data"
    eval_dataset.build(root, with_raw_day=True)
    out = tmp_path / "pred"
    args = ["-m", str(model_path), "-d", str(root), "-o", str(out)]
    code, data, stderr = _predict(args)
    assert code == 1 and data["ok"] is False
    assert [s["date"] for s in data["skipped"]] == [eval_dataset.RAW_DAY]
    assert data["skipped"][0]["reason"] == "raw" and data["written"] == 2
    assert not (out / f"{eval_dataset.RAW_DAY}.npy").exists()
    assert eval_dataset.RAW_DAY in stderr
    assert _predict([*args, "--allow-skipped"])[0] == 0


def test_dry_run_loads_nothing_and_writes_nothing(
    root: Path, model_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "pred"
    code, data, _ = _predict(["-m", str(model_path), "-d", str(root), "-o", str(out), "-n"])
    assert code == 0 and data["dryRun"] is True and data["toWrite"] == 2 and data["written"] == 0
    assert data["model"]["device"] is None and not out.exists()


def test_split_all_limit_and_dates_file(root: Path, model_path: Path, tmp_path: Path) -> None:
    base = ["-m", str(model_path), "-d", str(root), "-n"]
    assert _predict([*base, "-o", str(tmp_path / "a"), "--split", "all"])[1]["requestedDays"] == 4
    assert _predict([*base, "-o", str(tmp_path / "a"), "--split", "train"])[1]["requestedDays"] == 2
    assert (
        _predict([*base, "-o", str(tmp_path / "a"), "--split", "all", "--limit", "3"])[1][
            "requestedDays"
        ]
        == 3
    )
    dates = tmp_path / "dates.txt"
    dates.write_text("2017-11-20\n2017-01-02\n", encoding="utf-8")
    data = _predict([*base, "-o", str(tmp_path / "a"), "--split", "all", "--dates", str(dates)])[1]
    assert data["requestedDays"] == 2 and data["datesFile"] == str(dates)


def test_a_failing_day_is_reported_and_the_rest_is_written(tmp_path: Path) -> None:
    class Model:
        def predict_batch(self, cubes: Any) -> list[Any]:
            return [np.full((512, 512), 0.25, dtype=np.float32) for _ in cubes]

    def cube(date: str) -> Any:
        if date == "b":
            from chasm.data.errors import DataError

            raise DataError("no good")
        return np.zeros((8, 4, 4), dtype=np.float32)

    run = predict_days(cube, Model(), ["a", "b", "c"], tmp_path, batch_size=2)
    assert run.written == ["a", "c"] and run.failed == {"b": "no good"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.npy", "c.npy"]  # no .part files


def test_wrong_shape_from_the_model_is_a_failure_not_a_file(tmp_path: Path) -> None:
    class Model:
        def predict_batch(self, cubes: Any) -> list[Any]:
            return [np.zeros((8, 8), dtype=np.float32) for _ in cubes]

    run = predict_days(lambda _d: np.zeros((8, 2, 2)), Model(), ["a"], tmp_path)
    assert run.written == [] and "512x512" in run.failed["a"] and not list(tmp_path.iterdir())


def test_batches_give_the_same_maps_as_single_runs(root: Path, model_path: Path) -> None:
    predictor = ModelPredictor(compat.load_published_model(model_path))
    source = evaluate.DaySource(root, predict=predictor)
    cubes = [source.cube(d) for d in eval_dataset.TEST]
    together = predictor.predict_batch(cubes)
    for cube, probs in zip(cubes, together, strict=True):
        np.testing.assert_allclose(predictor(cube), probs, atol=1e-5)


def test_bad_arguments_exit_2_with_clean_stdout(
    root: Path, model_path: Path, tmp_path: Path
) -> None:
    for args in (
        ["-m", str(tmp_path / "missing.pt"), "-o", str(tmp_path / "o")],
        ["-m", str(model_path), "-o", str(tmp_path / "o"), "--split", "nope"],
        ["-m", str(model_path), "-o", str(tmp_path / "o"), "--batch-size", "0"],
    ):
        result = runner.invoke(app, ["train", "predict", *args])
        assert result.exit_code == 2 and result.stdout == ""


def test_unreadable_model_fails_on_stderr(root: Path, tmp_path: Path) -> None:
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a model")
    result = runner.invoke(
        app, ["train", "predict", "-m", str(bad), "-d", str(root), "-o", str(tmp_path / "o")]
    )
    assert result.exit_code == 1 and result.stdout == "" and result.stderr


def test_batch_stats_mode_uses_each_days_own_statistics(model_path: Path) -> None:
    import torch

    cube = np.random.default_rng(0).uniform(-1, 1, (8, 512, 512)).astype(np.float32)
    other = np.random.default_rng(1).uniform(-1, 1, (8, 512, 512)).astype(np.float32)
    model = compat.load_published_model(model_path)
    stored_before = [
        m.running_mean.clone()
        for m in model.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.running_mean is not None
    ]
    plain = ModelPredictor(model)
    batch = ModelPredictor(compat.load_published_model(model_path), batch_stats=True)
    # one day per batch: the result for a day does not depend on the day next to it
    alone = batch.predict_batch([cube])[0]
    together = batch.predict_batch([cube, other])[0]
    np.testing.assert_allclose(alone, together, atol=1e-6)
    assert not np.allclose(alone, plain(cube), atol=1e-4)  # it differs from the stored statistics
    # and the stored statistics were not touched
    stored_after = [
        m.running_mean
        for m in batch.model.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.running_mean is not None
    ]
    reference = [
        m.running_mean
        for m in compat.load_published_model(model_path).modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.running_mean is not None
    ]
    assert len(stored_before) == len(stored_after) == len(reference) > 0
    for a, b in zip(stored_after, reference, strict=True):
        torch.testing.assert_close(a, b)


def test_batch_stats_flag_reaches_the_cli(root: Path, model_path: Path, tmp_path: Path) -> None:
    plain = _predict(["-m", str(model_path), "-d", str(root), "-o", str(tmp_path / "a")])[0]
    flagged = _predict(
        ["-m", str(model_path), "-d", str(root), "-o", str(tmp_path / "b"), "--batch-stats"]
    )[0]
    assert plain == flagged == 0
    day = eval_dataset.TEST[0]
    assert not np.allclose(
        np.load(tmp_path / "a" / f"{day}.npy"), np.load(tmp_path / "b" / f"{day}.npy")
    )
