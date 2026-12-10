import numpy as np
import pytest

from chasm.train import metrics as m


def test_confusion_metrics_by_hand() -> None:
    c = m.Confusion(tp=6, fp=2, fn=4, tn=88)
    assert c.accuracy == pytest.approx(0.94)
    assert c.sensitivity == pytest.approx(0.6)
    assert c.specificity == pytest.approx(88 / 90)
    assert c.tss == pytest.approx(0.6 + 88 / 90 - 1)
    assert c.iou == pytest.approx(6 / 12)


def test_empty_cases() -> None:
    assert m.Confusion(tn=5).iou == 1.0  # nothing to find, nothing found
    assert np.isnan(m.Confusion(tn=5).tss)  # no positives: sensitivity undefined
    assert np.isnan(m.Confusion().accuracy)


def test_confusion_from_arrays_and_region() -> None:
    pred = np.array([[1, 1], [0, 0]], dtype=bool)
    label = np.array([[1, 0], [1, 0]], dtype=bool)
    assert m.confusion(pred, label) == m.Confusion(tp=1, fp=1, fn=1, tn=1)
    region = np.array([[1, 0], [1, 0]], dtype=bool)
    assert m.confusion(pred, label, region) == m.Confusion(tp=1, fp=0, fn=1, tn=0)
    with pytest.raises(ValueError):
        m.confusion(pred, label[:1])


def test_counts_add_up_over_days() -> None:
    acc = m.Accumulator()
    acc.add("a", m.Confusion(tp=1, fp=0, fn=1, tn=8))  # iou 0.5
    acc.add("b", m.Confusion(tp=3, fp=1, fn=0, tn=6))  # iou 0.75
    s = acc.scores()
    assert s.days == 2
    assert s.counts == m.Confusion(4, 1, 1, 14)
    assert s.pooled["iou"] == pytest.approx(4 / 6)  # pooled counts
    assert s.per_day["iou"] == pytest.approx(0.625)  # mean of the days
    assert s.pooled["accuracy"] == pytest.approx(0.9)


def test_per_day_mean_skips_days_where_a_metric_is_undefined() -> None:
    acc = m.Accumulator()
    acc.add("empty", m.Confusion(tn=10))  # TSS undefined
    acc.add("full", m.Confusion(tp=2, fn=2, tn=6))
    assert acc.scores().per_day["tss"] == pytest.approx(0.5 + 1 - 1)


def test_zero_filled_counts_undefined_days_as_zero() -> None:
    """The authors' table script: no positive label -> sensitivity 0; empty union -> IoU 0."""
    empty = m.Confusion(tn=10)
    assert empty.zero_filled() == {"accuracy": 1.0, "tss": 0.0, "iou": 0.0, "dice": 0.0}
    miss = m.Confusion(fp=2, tn=8)  # label empty, false alarms: TSS = 0 - 0.2
    assert miss.zero_filled()["tss"] == pytest.approx(-0.2)
    acc = m.Accumulator()
    acc.add("empty", empty)
    acc.add("full", m.Confusion(tp=2, fn=2, tn=6))
    s = acc.scores()
    assert s.zero_filled["tss"] == pytest.approx((0.0 + 0.5) / 2)  # per_day skips the empty day
    assert s.zero_filled["iou"] == pytest.approx((0.0 + 0.5) / 2)
    assert s.zero_filled["accuracy"] == pytest.approx((1.0 + 0.8) / 2)


def test_fixed_band_is_the_old_columns() -> None:
    assert m.central_band_columns(512) == slice(160, 351)
    assert m.central_band_columns(64) == slice(20, 44)
    mask = m.central_band_mask(512)
    assert mask.shape == (512, 512)
    assert mask[:, 160:351].all() and not mask[:, :160].any() and not mask[:, 351:].any()


def test_header_band_is_400_arcsec_either_side_of_centre() -> None:
    # 512 / 2.2 px per solar radius; a 960 arcsec Sun: 4.125 arcsec/px, 400" = 96.97 px
    px = 512 / 2.2
    cols = m.central_band_columns(512, rsun_obs=960.0, rsun_px=px)
    assert (cols.start, cols.stop) == (159, 353)
    # centre is between columns 255 and 256 -> symmetric
    assert cols.start + cols.stop - 1 == 511
    near_the_old = m.central_band_columns(512, rsun_obs=975.77, rsun_px=px)
    assert (near_the_old.start, near_the_old.stop) == (161, 351)  # old 160:351 within a column
    # a larger Sun in arcsec (closer to the Sun) covers fewer pixels for the same 400"
    narrower = m.central_band_columns(512, rsun_obs=975.77, rsun_px=px)
    assert narrower.start >= cols.start and narrower.stop <= cols.stop


def test_header_band_is_close_to_the_old_columns_for_real_radii() -> None:
    px = 232.72727272727266
    for rsun_obs in (943.6, 960.0, 975.77):  # the range seen in the 2017-2024 headers
        cols = m.central_band_columns(512, rsun_obs=rsun_obs, rsun_px=px)
        assert abs(cols.start - 160) <= 4 and abs(cols.stop - 351) <= 4


def test_band_arguments_are_validated() -> None:
    with pytest.raises(ValueError):
        m.central_band_columns(512, rsun_obs=-1.0, rsun_px=232.0)
    with pytest.raises(ValueError):
        m.central_band_columns(512, rsun_obs=960.0, rsun_px=232.0, half_width_arcsec=-1.0)


def test_disk_mask_is_a_centred_circle() -> None:
    disk = m.disk_mask(512, 512 / 2.2)
    assert disk[256, 256] and not disk[0, 0]
    assert disk.sum() == pytest.approx(np.pi * (512 / 2.2) ** 2, rel=0.01)
    assert (disk == disk[::-1]).all() and (disk == disk[:, ::-1]).all()


def _synthetic(seed: int = 0, n: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    label = rng.random(n) < 0.15
    # positives score high, negatives low, with overlap
    probs = np.where(label, rng.beta(5, 2, n), rng.beta(1, 6, n))
    return probs, label


def _brute_force(probs: np.ndarray, label: np.ndarray, thresholds: np.ndarray) -> float:
    best_t, best_s = 0.0, -1.0
    for t in thresholds:
        c = m.confusion(probs >= t, label)
        s = (c.accuracy + c.tss + c.iou) / 3
        if s > best_s:
            best_t, best_s = float(t), s
    return best_t


def test_threshold_search_finds_the_same_optimum_as_brute_force() -> None:
    probs, label = _synthetic()
    found = m.optimize_threshold(probs, label, n_candidates=1000)
    best = _brute_force(probs, label, np.linspace(0, 1, 2001))
    assert found.threshold == pytest.approx(best, abs=0.02)
    c = m.confusion(probs >= found.threshold, label)
    assert found.score == pytest.approx((c.accuracy + c.tss + c.iou) / 3, abs=1e-3)
    assert found.accuracy == pytest.approx(c.accuracy, abs=1e-3)
    assert 0.0 < found.threshold < 1.0
    assert found.candidates <= 1000


def test_streaming_equals_one_shot() -> None:
    probs, label = _synthetic(1, 6000)
    once = m.optimize_threshold(probs, label)
    streamed = m.optimize_threshold(
        np.split(probs, 6), np.split(label, 6)
    )  # six "days", never stacked
    assert streamed == once


def test_threshold_search_respects_the_region() -> None:
    probs, label = _synthetic(2, 4000)
    region = np.arange(4000) < 2000
    # the second half is made hostile: inverted scores would move the optimum if it were counted
    bad = probs.copy()
    bad[~region] = 1.0 - bad[~region]
    assert m.optimize_threshold(bad, label, region=region) == m.optimize_threshold(
        probs[region], label[region]
    )


def test_perfect_predictions_score_one() -> None:
    label = np.zeros(1000, dtype=bool)
    label[:100] = True
    r = m.optimize_threshold(label.astype(float), label)
    assert (r.accuracy, r.tss, r.iou) == (1.0, 1.0, 1.0)
    assert 0.0 < r.threshold <= 1.0


def test_threshold_search_input_errors() -> None:
    with pytest.raises(ValueError, match="differ"):
        m.ThresholdSearch().add(np.zeros(3), np.zeros(4, dtype=bool))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        m.ThresholdSearch().add(np.array([1.5]), np.array([True]))
    with pytest.raises(ValueError, match="no pixels"):
        m.ThresholdSearch().best()
    one_class = m.ThresholdSearch()
    one_class.add(np.linspace(0, 1, 50), np.zeros(50, dtype=bool))
    with pytest.raises(ValueError, match="single class"):
        one_class.best()


def test_few_candidates_still_work() -> None:
    probs, label = _synthetic(3)
    assert m.optimize_threshold(probs, label, n_candidates=5).candidates <= 5
