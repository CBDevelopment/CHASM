"""The authors' evaluation: per-metric threshold search, per-image CSV, summary, LaTeX."""

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from chasm.cli import app
from chasm.contract import CONTRACT
from chasm.train import metrics, paper
from tests import eval_dataset
from tests.test_json_contract import check_fields

runner = CliRunner()


# ------------------------------------------------ the authors' code, copied as the reference


def _reference_candidates(
    outputs: list[Any], max_thresholds: int, min_threshold: float = 0.5
) -> Any:
    """`find_binary_search_thresholds` of threshold_search.py (without the plot)."""
    flattened = np.concatenate([o.flatten() for o in outputs])
    flattened = flattened[flattened >= min_threshold]
    if len(flattened) == 0:
        return [min_threshold]
    num = min(max_thresholds, len(np.unique(flattened)))
    if num <= 1:
        return [min_threshold]
    thresholds = np.unique(np.percentile(flattened, np.linspace(0, 100, num)))
    if thresholds[0] > min_threshold:
        thresholds = np.insert(thresholds, 0, min_threshold)
    return thresholds


def _reference_metrics(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """`calculate_metrics` of threshold_search.py."""
    tp = np.sum(y_true & y_pred)
    fp = np.sum(y_pred & (1 - y_true))
    fn = np.sum((1 - y_pred) & y_true)
    tn = np.sum((1 - y_pred) & (1 - y_true))
    pod = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    union = np.sum(y_true | y_pred)
    return {
        "tss": pod - far,
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "iou": tp / union if union > 0 else 0.0,
        "dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _reference_search(
    outputs: list[Any], masks: list[Any], n: int, floor: float = 0.5
) -> dict[str, dict[str, Any]]:
    """`optimize_thresholds` of threshold_search.py without multiprocessing."""
    y_true = np.concatenate([m.flatten() for m in masks])
    results = {k: {"threshold": 0, "score": -1} for k in ("tss", "accuracy", "iou", "dice")}
    for threshold in _reference_candidates(outputs, n, floor):
        y_pred = np.concatenate([(o >= threshold).flatten() for o in outputs])
        m = _reference_metrics(y_true, y_pred)
        for name in results:
            if m[name] > results[name]["score"]:
                results[name] = {"threshold": threshold, "score": m[name], **m}
    return results


def _synthetic(seed: int, days: int = 4, size: int = 48) -> tuple[list[Any], list[Any]]:
    rng = np.random.default_rng(seed)
    masks, outputs = [], []
    for _ in range(days):
        mask = np.zeros((size, size), dtype=np.int16)
        mask[rng.integers(5, 20) : 30, rng.integers(5, 20) : 35] = 1
        noise = rng.normal(0, 0.25, mask.shape)
        probs = np.clip(0.15 + 0.7 * mask + noise, 0, 1).astype(np.float32)
        masks.append(mask)
        outputs.append(probs)
    return outputs, masks


@pytest.mark.parametrize("floor", [0.5, 0.0])
@pytest.mark.parametrize("n", [5, 50, 200, 1000])
def test_search_equals_the_authors_threshold_search(n: int, floor: float) -> None:
    outputs, masks = _synthetic(n)
    expected = _reference_search(outputs, masks, n, floor)
    search = paper.PaperSearch(floor)
    for p, m in zip(outputs, masks, strict=True):
        search.add(p, m.astype(bool))
    got = search.best(n)
    assert got.candidates == len(_reference_candidates(outputs, n, floor))
    for name in paper.METRICS:
        want, have = expected[name], got.best[name]
        assert have.threshold == pytest.approx(want["threshold"], abs=1e-12), name
        assert have.score == pytest.approx(want["score"], abs=1e-12), name
        assert (have.tp, have.fp, have.fn, have.tn) == (
            want["tp"],
            want["fp"],
            want["fn"],
            want["tn"],
        )


def test_search_restricted_to_a_region_equals_cropping() -> None:
    outputs, masks = _synthetic(3)
    band = metrics.central_band_mask(48)
    search = paper.PaperSearch()
    for p, m in zip(outputs, masks, strict=True):
        search.add(p, m.astype(bool), band)
    cropped = _reference_search([p[band] for p in outputs], [m[band] for m in masks], 200)
    got = search.best(200)
    for name in paper.METRICS:
        assert got.best[name].threshold == pytest.approx(cropped[name]["threshold"], abs=1e-12)
        assert got.best[name].tn == cropped[name]["tn"]


def test_candidates_start_at_one_half_and_handle_degenerate_inputs() -> None:
    assert list(paper.candidate_thresholds(np.array([0.1, 0.2]), 200)) == [0.5]
    assert list(paper.candidate_thresholds(np.array([0.9, 0.9]), 200)) == [0.5]
    cands = paper.candidate_thresholds(np.array([0.6, 0.7, 0.8, 0.9]), 200)
    assert cands[0] == 0.5 and cands[1] == pytest.approx(0.6) and cands[-1] == pytest.approx(0.9)
    assert len(paper.candidate_thresholds(np.linspace(0.5, 1, 5000), 20)) == 20


def test_ties_pick_the_lowest_threshold_and_empty_search_is_an_error() -> None:
    search = paper.PaperSearch()
    probs = np.array([[0.2, 0.6, 0.6, 0.9]], dtype=np.float32)
    search.add(probs, np.array([[False, True, True, True]]))
    best = search.best(200)
    assert best.best["iou"].threshold == 0.5  # 0.5 and 0.6 tie
    with pytest.raises(ValueError, match="no pixels"):
        paper.PaperSearch().best()


def test_months() -> None:
    assert paper.parse_months("12, 11") == (11, 12)
    for bad in ("", "0", "13", "a,b", "11,"):
        if bad == "11,":
            assert paper.parse_months(bad) == (11,)
        else:
            with pytest.raises(ValueError, match="months"):
                paper.parse_months(bad)
    days = ["2017-01-02", "2017-11-03", "2018-12-31"]
    assert paper.days_in_months(days, (11, 12)) == days[1:]


# ---------------------------------------------------------------------------- per-image rows


def _day(probs: Any, label: Any, date: str = "2017-11-20") -> Any:
    from chasm.train.evaluate import Day

    band = metrics.central_band_mask(probs.shape[0])
    return Day(date, probs, label, {"full": None, "band": band}, np.ones(probs.shape, bool))


def test_image_row_values_and_strict_threshold() -> None:
    size = 512
    label = np.zeros((size, size), bool)
    label[:, 200:300] = True  # inside the band 160:351
    probs = np.zeros((size, size), np.float32)
    probs[:, 250:400] = 0.9
    probs[0, 0] = 0.5  # exactly at the threshold: not positive (strict >)
    table = paper.ImageTable(0.5, paper.fixed_band_mask())
    table.add(_day(probs, label))
    row = table.rows[0]
    assert row["full_tp"] == 50 * size and row["full_fp"] == 100 * size
    assert row["full_fn"] == 50 * size and row["full_tn"] == size * size - 200 * size
    assert row["full_pod"] == pytest.approx(0.5)
    assert row["full_far"] == pytest.approx(100 / 412)
    assert row["full_tss"] == pytest.approx(0.5 - 100 / 412)
    assert row["full_iou"] == pytest.approx(50 / 200)
    assert row["full_dice"] == pytest.approx(100 / 250)
    # the band keeps columns 160:351 only: positives 200:300, predictions 250:351
    assert row["band_tp"] == 50 * size and row["band_fp"] == 51 * size
    assert row["band_tp"] + row["band_fp"] + row["band_fn"] + row["band_tn"] == 191 * size


def test_empty_day_has_zero_iou_zero_tss_and_no_dice() -> None:
    zeros = np.zeros((512, 512), np.float32)
    table = paper.ImageTable(0.5, paper.fixed_band_mask())
    table.add(_day(zeros, np.zeros((512, 512), bool)))
    row = table.rows[0]
    assert row["full_iou"] == 0.0 and row["full_tss"] == 0.0 and row["full_accuracy"] == 1.0
    assert math.isnan(row["full_dice"])


def test_csv_summary_and_latex(tmp_path: Path) -> None:
    rows = []
    for date, tp, dice_defined in (
        ("2017-01-05", 10, True),  # not a Nov-Dec day: left out of the summary
        ("2017-11-05", 8, True),
        ("2017-12-05", 0, False),
    ):
        table = paper.ImageTable(0.5, paper.fixed_band_mask())
        label = np.zeros((512, 512), bool)
        probs = np.zeros((512, 512), np.float32)
        if dice_defined:
            label[:tp, :tp] = True
            probs[:tp, :tp] = 0.9
        table.add(_day(probs, label, date))
        rows += table.rows
    path = tmp_path / "out" / "rows.csv"
    paper.write_csv(path, rows[::-1])
    with path.open(newline="", encoding="utf-8") as fh:
        read = list(csv.DictReader(fh))
    assert list(read[0]) == paper.CSV_COLUMNS
    assert [r["date"] for r in read] == ["2017-01-05", "2017-11-05", "2017-12-05"]
    assert read[2]["full_dice"] == "" and read[1]["full_dice"] == "1.0"
    assert not list(path.parent.glob("*.part"))
    days, summary = paper.summarize(rows)
    assert days == 2
    # pandas semantics: the undefined Dice of Dec 5 is skipped, IoU counts it as 0
    assert summary["full"]["dice"] == pytest.approx(1.0)
    assert summary["full"]["iou"] == pytest.approx(0.5)
    assert summary["full"]["accuracy"] == pytest.approx((1 + 1) / 2)
    paper.write_summary_csv(tmp_path / "s.csv", "m_1", summary)
    lines = (tmp_path / "s.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "Model,Mean IoU,Mean Accuracy,Mean Dice Score,Mean TSS"
    assert lines[1].startswith("m_1,0.5,1.0,1.0,") and lines[2].startswith("m_1 (Central Band),")
    paper.write_latex(tmp_path / "t.tex", "m_1", summary)
    tex = (tmp_path / "t.tex").read_text(encoding="utf-8")
    assert tex.startswith("\\begin{tabular}{lllll}\n\\hline\n") and tex.rstrip().endswith(
        "\\end{tabular}"
    )
    assert "m\\_1 (Central Band)" in tex and "Mean Dice Score" in tex and tex.count("\\hline") == 3


def test_confusion_has_dice_without_changing_the_other_numbers() -> None:
    c = metrics.Confusion(tp=6, fp=2, fn=2, tn=90)
    assert c.dice == pytest.approx(12 / 16)
    assert c.as_dict()["accuracy"] == pytest.approx(0.96) and c.iou == pytest.approx(0.6)
    assert math.isnan(metrics.Confusion(tn=5).dice)
    assert metrics.Confusion(tn=5).zero_filled()["dice"] == 0.0


# ------------------------------------------------------------------------------------- the CLI


@pytest.fixture
def root(tmp_path: Path) -> Path:
    pytest.importorskip("astropy")
    root = tmp_path / "data"
    eval_dataset.build(root)
    return root


@pytest.fixture
def preds(root: Path, tmp_path: Path) -> Path:
    """Noisy predictions of every day, so searches have something to find."""
    from chasm.data.sdo import SdoDataset

    folder = tmp_path / "preds"
    folder.mkdir()
    ds = SdoDataset(root)
    rng = np.random.default_rng(1)
    for day in [*eval_dataset.TRAIN, *eval_dataset.TEST]:
        label = ds.read_label(day).astype(np.float32)
        noise = rng.normal(0, 0.2, label.shape)
        np.save(folder / f"{day}.npy", np.clip(0.2 + 0.6 * label + noise, 0, 1).astype(np.float32))
    return folder


def _eval(args: list[str], code: int = 0) -> dict[str, Any]:
    result = runner.invoke(app, ["train", "eval", *args, "--json"])
    assert result.exit_code == code, result.stderr
    out: dict[str, Any] = json.loads(result.stdout)["data"] if result.stdout.strip() else {}
    return out


def test_search_json_matches_the_contract_and_the_reference(root: Path, preds: Path) -> None:
    data = _eval(
        [
            "--predictions",
            str(preds),
            "-d",
            str(root),
            "--threshold",
            "search",
            "--search-months",
            "11,12",
        ]
    )
    check_fields(data, CONTRACT["train eval"].data, "train eval")
    assert data["thresholdMode"] == "search" and data["search"]["months"] == [11, 12]
    assert data["search"]["days"] == 2 and data["search"]["candidates"] == 200
    outputs = [np.load(preds / f"{d}.npy") for d in eval_dataset.TEST]
    from chasm.data.sdo import SdoDataset

    masks = [SdoDataset(root).read_label(d).astype(np.int16) for d in eval_dataset.TEST]
    expected = _reference_search(outputs, masks, 200)
    got = data["search"]["regions"]["full"]["metrics"]
    for name in paper.METRICS:
        assert got[name]["threshold"] == pytest.approx(expected[name]["threshold"], abs=1e-12)
        assert got[name]["tp"] == expected[name]["tp"] and got[name]["tn"] == expected[name]["tn"]
    kinds = {r["thresholdKind"] for r in data["results"]}
    assert kinds == {"fixed", "search-tss", "search-accuracy", "search-iou", "search-dice"}
    iou_row = next(
        r for r in data["results"] if r["thresholdKind"] == "search-iou" and r["region"] == "full"
    )
    assert iou_row["pooled"]["iou"] == pytest.approx(expected["iou"]["score"], abs=1e-9)


def test_search_default_months_are_the_train_months_and_candidates_apply(
    root: Path, preds: Path
) -> None:
    data = _eval(
        ["--predictions", str(preds), "-d", str(root), "--threshold", "search", "--candidates", "7"]
    )
    assert data["search"]["months"] == list(range(1, 11)) and data["search"]["days"] == 2
    assert data["search"]["regions"]["full"]["candidates"] <= 8  # 7 percentiles, plus 0.5


def test_search_with_no_readable_day_fails(root: Path, tmp_path: Path) -> None:
    only_test = tmp_path / "p"
    only_test.mkdir()
    np.save(only_test / f"{eval_dataset.TEST[0]}.npy", np.zeros((512, 512), np.float32))
    result = runner.invoke(
        app,
        [
            "train",
            "eval",
            "--predictions",
            str(only_test),
            "-d",
            str(root),
            "--threshold",
            "search",
        ],
    )
    assert result.exit_code == 1 and "cannot search" in result.stderr


@pytest.mark.parametrize(
    "extra",
    [
        ["--search-months", "11,12"],  # without --threshold search
        ["--candidates", "10"],  # with a fixed threshold
        ["--search-floor", "0"],  # without --threshold search
        ["--threshold", "search", "--search-months", "13"],
        ["--threshold", "search", "--search-months", "x"],
        ["--candidates", "1"],
    ],
)
def test_search_flag_misuse_is_a_usage_error(root: Path, preds: Path, extra: list[str]) -> None:
    result = runner.invoke(
        app, ["train", "eval", "--predictions", str(preds), "-d", str(root), *extra]
    )
    assert result.exit_code == 2 and result.stdout == ""


def test_optimize_still_works_and_takes_candidates(root: Path, preds: Path) -> None:
    data = _eval(
        [
            "--predictions",
            str(preds),
            "-d",
            str(root),
            "--threshold",
            "optimize",
            "--candidates",
            "50",
        ]
    )
    assert data["thresholdMode"] == "optimize" and data["search"] is None
    assert data["optimization"]["candidates"]["full"] <= 50


def test_per_image_csv_and_latex(root: Path, preds: Path, tmp_path: Path) -> None:
    csv_path, tex = tmp_path / "o" / "rows.csv", tmp_path / "o" / "t.tex"
    data = _eval(
        ["--predictions", str(preds), "-d", str(root), "--threshold", "0.6",
         "--per-image-csv", str(csv_path), "--latex", str(tex)]
    )  # fmt: skip
    check_fields(data, CONTRACT["train eval"].data, "train eval")
    per = data["perImage"]
    assert per["rows"] == 2 and per["threshold"] == 0.6 and per["thresholdKind"] == "fixed"
    assert per["bandColumns"] == "160:351" and per["summaryDays"] == 2
    rows = list(csv.DictReader(csv_path.open(newline="", encoding="utf-8")))
    assert [r["date"] for r in rows] == eval_dataset.TEST
    r = rows[0]
    assert (
        int(r["full_tp"]) + int(r["full_fp"]) + int(r["full_fn"]) + int(r["full_tn"]) == 512 * 512
    )
    assert (
        int(r["band_tp"]) + int(r["band_fp"]) + int(r["band_fn"]) + int(r["band_tn"]) == 191 * 512
    )
    summary = list(csv.reader((tmp_path / "o" / "rows.summary.csv").open(encoding="utf-8")))
    assert summary[0][0] == "Model" and summary[1][0] == "preds-vs-SWPCDATA"
    assert float(summary[1][1]) == pytest.approx(round(per["summary"]["full"]["iou"], 3))
    assert "\\begin{tabular}" in tex.read_text(encoding="utf-8")
    # the CSV rows agree with the table at the same threshold (pooled counts of the rows)
    tp = sum(int(x["full_tp"]) for x in rows)
    full = next(x for x in data["results"] if x["region"] == "full")
    assert tp == full["counts"]["tp"]  # (no pixel sits exactly at 0.6 in float32 noise)


def test_per_image_threshold_follows_the_search_and_band_option(
    root: Path, preds: Path, tmp_path: Path
) -> None:
    out = tmp_path / "r.csv"
    data = _eval(
        ["--predictions", str(preds), "-d", str(root), "--threshold", "search",
         "--search-months", "11,12", "--per-image-csv", str(out), "--band", "header"]
    )  # fmt: skip
    best = data["search"]["regions"]["full"]["metrics"]["iou"]["threshold"]
    assert (
        data["perImage"]["threshold"] == best
        and data["perImage"]["thresholdKind"] == "searched-iou"
    )
    assert data["perImage"]["bandColumns"] == "header"


def test_human_output_shows_the_search_and_summary(root: Path, preds: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["train", "eval", "--predictions", str(preds), "-d", str(root), "--threshold", "search",
         "--search-months", "11,12", "--latex", str(tmp_path / "t.tex")],
    )  # fmt: skip
    assert result.exit_code == 0, result.stderr
    for needle in ("search, full", "TSS", "DICE", "Mean over", "full:"):
        assert needle in result.stdout
