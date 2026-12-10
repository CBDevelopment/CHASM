from pathlib import Path

import numpy as np
import pytest

from chasm.data.sdo import SdoDataset
from chasm.prep.sdo import training_mask
from chasm.train.days import (
    DayStore,
    estimate_memory_bytes,
    scan_days,
    take_spread,
)
from tests.train_data import DAYS, build, label, write_fits_day, write_mask

torch = pytest.importorskip("torch")
from chasm.train.dataset import CHDataset  # noqa: E402


@pytest.fixture
def world(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    root, cubes = tmp_path / "data", tmp_path / "cubes"
    return root, cubes, build(root, cubes)


def test_label_is_flipped_into_map_orientation_and_reduced(
    world: tuple[Path, Path, list[str]],
) -> None:
    root, cubes, days = world
    store = DayStore(SdoDataset(root), cubes)
    ds = CHDataset(store, days[:1], 64, augment=False)
    _x, y = ds[0]
    expected = training_mask(np.flipud(label(0)), 64)
    assert y.shape == (1, 64, 64)
    assert np.array_equal(y[0].numpy(), expected)
    # the unflipped orientation would be a different picture
    assert not np.array_equal(y[0].numpy(), training_mask(label(0), 64))
    # >= 0.1 threshold after the block mean: a partly covered block is positive
    assert set(np.unique(y.numpy())) <= {0.0, 1.0}


def test_input_is_normalized_at_512_then_block_reduced(
    world: tuple[Path, Path, list[str]],
) -> None:
    root, cubes, days = world
    store = DayStore(SdoDataset(root), cubes)
    cube = np.load(cubes / f"{days[0]}.npy").astype(np.float32)
    x, _y = CHDataset(store, days[:1], 32, augment=False)[0]
    ref = cube.reshape(8, 32, 16, 32, 16).mean(axis=(2, 4))
    assert x.shape == (8, 32, 32)
    assert np.allclose(x.numpy(), ref, atol=1e-6)
    full, _ = CHDataset(store, days[:1], 512, augment=False)[0]
    assert np.allclose(full.numpy(), cube)


def test_flips_use_the_injected_generator_and_move_both_arrays(
    world: tuple[Path, Path, list[str]],
) -> None:
    root, cubes, days = world
    store = DayStore(SdoDataset(root), cubes)
    plain = CHDataset(store, days[:1], 16, augment=False)
    x0, y0 = plain[0]
    seen = set()
    for seed in range(8):
        a = CHDataset(store, days[:1], 16, rng=np.random.default_rng(seed))
        b = CHDataset(store, days[:1], 16, rng=np.random.default_rng(seed))
        (xa, ya), (xb, yb) = a[0], b[0]
        assert torch.equal(xa, xb) and torch.equal(ya, yb)  # same generator -> same flips
        # rows flipped, columns flipped, both or neither: x and y always agree
        for fv in (False, True):
            for fh in (False, True):
                ex, ey = x0, y0
                if fv:
                    ex, ey = ex.flip(1), ey.flip(1)
                if fh:
                    ex, ey = ex.flip(2), ey.flip(2)
                if torch.equal(xa, ex) and torch.equal(ya, ey):
                    seen.add((fv, fh))
    assert len(seen) >= 3  # all four combinations occur over eight draws, at least three here


def test_flip_probability_zero_and_one(world: tuple[Path, Path, list[str]]) -> None:
    root, cubes, days = world
    store = DayStore(SdoDataset(root), cubes)
    x0, y0 = CHDataset(store, days[:1], 16, augment=False)[0]
    x, y = CHDataset(store, days[:1], 16, flip_prob=0.0)[0]
    assert torch.equal(x, x0) and torch.equal(y, y0)
    x, y = CHDataset(store, days[:1], 16, flip_prob=1.0)[0]
    assert torch.equal(x, x0.flip(1).flip(2)) and torch.equal(y, y0.flip(1).flip(2))


def test_positive_weight_is_the_old_norm(world: tuple[Path, Path, list[str]]) -> None:
    root, cubes, days = world
    ds = CHDataset(DayStore(SdoDataset(root), cubes), days, 32, augment=False)
    ys = np.stack([training_mask(np.flipud(label(i)), 32) for i in range(len(days))])
    assert ds.positive_weight() == pytest.approx(ys.sum() / (1 - ys).sum())


def test_uncached_store_reads_on_demand(world: tuple[Path, Path, list[str]]) -> None:
    root, cubes, days = world
    store = DayStore(SdoDataset(root), cubes, cache=False)
    x, _ = CHDataset(store, days[:1], 16, augment=False)[0]
    assert x.shape == (8, 16, 16) and store.cubes_from_cache >= 1


# --------------------------------------------------------------------------- scanning


def test_scan_skips_raw_missing_and_unreadable_days(tmp_path: Path) -> None:
    root = tmp_path / "data"
    days = ["2017-01-01", "2017-01-02", "2017-01-03", "2017-01-04", "2017-01-05"]
    for d in days:
        write_mask(root, d)
    write_fits_day(root, days[0])  # fine
    write_fits_day(root, days[1], size=1024)  # raw map
    write_fits_day(root, days[2], only=(94, 131))  # missing wavelengths
    write_fits_day(root, days[3])
    SdoDataset(root).aia_path(days[3], 193).write_bytes(b"junk")  # unreadable
    scan = scan_days(SdoDataset(root), days)
    assert scan.used == [days[0]]
    reasons = {s.date: s.reason for s in scan.skipped}
    assert reasons[days[4]] == "missing"  # a mask but no maps
    assert reasons[days[1]] == "raw"
    assert reasons[days[2]] == "missing"
    assert reasons[days[3]] == "unreadable"
    assert scan.counts()["raw"] == 1


def test_extra_aia_dir_overlay_replaces_the_raw_map(tmp_path: Path) -> None:
    root, overlay = tmp_path / "data", tmp_path / "converted"
    day = "2017-01-02"
    write_mask(root, day)
    write_fits_day(root, day, size=1024)
    assert [s.reason for s in scan_days(SdoDataset(root), [day]).skipped] == ["raw"]
    write_fits_day(overlay, day, size=512)
    scan = scan_days(SdoDataset(root, [overlay]), [day])
    assert scan.used == [day] and not scan.skipped
    # the data folder was only read, never written; the overlay is searched first
    sdo = SdoDataset(root, [overlay])
    assert sdo.aia_path(day, 193).is_relative_to(overlay)
    assert SdoDataset(root).aia_path(day, 193).is_relative_to(root)


def test_scan_limit_tops_up_from_other_days(tmp_path: Path) -> None:
    root = tmp_path / "data"
    days = [f"2017-01-{i:02d}" for i in range(1, 9)]
    for i, d in enumerate(days):
        write_mask(root, d)
        write_fits_day(root, d, size=1024 if i in (0, 3) else 512)
    scan = scan_days(SdoDataset(root), days, limit=4)
    assert len(scan.used) == 4
    assert all(s.reason == "raw" for s in scan.skipped)


def test_cached_cube_makes_a_day_usable_without_fits(world: tuple[Path, Path, list[str]]) -> None:
    root, cubes, days = world
    assert scan_days(SdoDataset(root), days).used == []
    assert scan_days(SdoDataset(root), days, cubes_dir=cubes).used == sorted(days)


def test_warm_reports_unreadable_days(world: tuple[Path, Path, list[str]]) -> None:
    root, cubes, days = world
    (cubes / f"{days[1]}.npy").write_bytes(b"not an npy")
    good, bad = DayStore(SdoDataset(root), cubes).warm(days)
    assert days[1] not in good and [b.date for b in bad] == [days[1]]


def test_take_spread_and_memory_estimate() -> None:
    assert take_spread(DAYS, 2) == [DAYS[0], DAYS[-1]]
    assert take_spread(DAYS, None) == DAYS
    assert estimate_memory_bytes(10, 512) == 10 * (8 * 512 * 512 * 2 + 512 * 512)
    assert estimate_memory_bytes(10, 64) > estimate_memory_bytes(10, 512)
