"""Mask packing, outlines, merge/subtract, area filter, loading (SEL, RND, MRG, DAT rows)."""

from pathlib import Path

import numpy as np
import pytest

from chasm.data.npz import save_npz
from chasm.gui.config import AreaFilter, GuiError
from chasm.gui.masks import (
    PackedMask,
    iter_filtered,
    load_masks,
    merge,
    read_mask,
    subtract,
    to_outline,
)
from tests.gui_dataset import (
    FIXTURE_MAX_AREA,
    FIXTURE_MIN_AREA,
    HEIGHT,
    WIDTH,
    make_dataset,
    mask_array,
)

FIX = AreaFilter(FIXTURE_MIN_AREA, FIXTURE_MAX_AREA)


def rect(r0: int, r1: int, c0: int, c1: int, shape: tuple[int, int] = (100, 200)) -> np.ndarray:
    a = np.zeros(shape, dtype=bool)
    a[r0:r1, c0:c1] = True
    return a


def poly_area(ring: list[list[int]]) -> float:
    xs = np.array([p[0] for p in ring], dtype=float)
    ys = np.array([p[1] for p in ring], dtype=float)
    return abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1)))) / 2


def test_pack_roundtrip_odd_shapes() -> None:
    """DAT-16: bit-packed storage is lossless, including shapes not divisible by 8."""
    rng = np.random.default_rng(0)
    for shape in ((7, 13), (1, 1), (150, 200), (33, 5)):
        seg = rng.random(shape) > 0.5
        packed = PackedMask.pack(seg)
        assert packed.area == int(seg.sum())
        np.testing.assert_array_equal(packed.unpack(), seg)
        assert packed.bits.nbytes <= seg.size // 8 + 1


def test_polygons_scaled_to_display() -> None:
    """RND-02: coordinates are in display pixels."""
    seg = rect(20, 60, 40, 120)  # 100x200 full size
    out = to_outline(seg, (100, 50))  # half size
    xs = [p[0] for ring in out.polygons for p in ring]
    ys = [p[1] for ring in out.polygons for p in ring]
    assert (min(xs), max(xs)) == (20, 59) and (min(ys), max(ys)) == (10, 29)
    assert out.bbox == [20, 10, 40, 20]


def test_polygon_area_close_to_mask_area() -> None:
    """RND-02."""
    seg = rect(10, 90, 30, 170)
    out = to_outline(seg, (200, 100))
    assert len(out.polygons) == 1
    assert poly_area(out.polygons[0]) == pytest.approx(int(seg.sum()), rel=0.05)


def test_two_component_mask_two_rings_one_id() -> None:
    """SEL-12: one mask, one entry per external contour."""
    seg = rect(10, 30, 10, 40) | rect(60, 90, 100, 180)
    out = to_outline(seg, (200, 100))
    assert len(out.polygons) == 2


def test_hole_is_filled() -> None:
    """SEL-13: only external contours; the hole is part of the shape."""
    seg = rect(10, 90, 10, 190)
    seg[30:70, 50:150] = False
    out = to_outline(seg, (200, 100))
    assert len(out.polygons) == 1
    assert poly_area(out.polygons[0]) > int(seg.sum()) * 1.3  # hole counted in


def test_speck_still_has_a_polygon() -> None:
    seg = rect(10, 11, 10, 12)
    out = to_outline(seg, (200, 100))
    assert out.polygons and out.bbox[2] >= 1


def test_empty_mask_has_no_polygons() -> None:
    assert to_outline(np.zeros((10, 10), dtype=bool), (10, 10)).polygons == []


def test_area_filter_bounds_inclusive() -> None:
    """SEL-14, DAT-05."""
    f = AreaFilter(100, 200)
    assert [f.accepts(a) for a in (99, 100, 150, 200, 201)] == [False, True, True, True, False]


def test_default_bounds() -> None:
    """DAT-05 / decision 15: 5000..1,000,000 by default."""
    f = AreaFilter()
    assert (f.min_area, f.max_area) == (5000, 1_000_000)


def test_merge_is_logical_or() -> None:
    """MRG-04."""
    a, b = rect(0, 10, 0, 10), rect(5, 15, 5, 15)
    np.testing.assert_array_equal(merge([a, b]), a | b)


def test_merge_three_masks() -> None:
    """MRG-04."""
    ms = [rect(0, 5, 0, 5), rect(10, 15, 10, 15), rect(20, 25, 20, 25)]
    assert int(merge(ms).sum()) == 75


def test_merge_needs_two() -> None:
    """MRG-04, MRG-08."""
    with pytest.raises(GuiError) as e:
        merge([rect(0, 5, 0, 5)])
    assert e.value.status == 422 and "at least two" in e.value.message


def test_subtract_first_minus_second() -> None:
    """MRG-05."""
    a, b = rect(0, 10, 0, 10), rect(5, 15, 5, 15)
    np.testing.assert_array_equal(subtract(a, b), a & ~b)


def test_subtract_order_matters() -> None:
    """MRG-05."""
    a, b = rect(0, 10, 0, 10), rect(5, 15, 5, 15)
    assert not np.array_equal(subtract(a, b), subtract(b, a))


def test_empty_result_rejected() -> None:
    """MRG-09 / decision 12: an empty result is refused."""
    a = rect(0, 10, 0, 10)
    with pytest.raises(GuiError) as e:
        subtract(a, a)
    assert (e.value.status, e.value.code) == (422, "empty_result")


# ------------------------------------------------------------------------------ loading


def test_load_published_layout(tmp_path: Path) -> None:
    """DAT-03, DAT-05, DAT-06: published npz, filtered by stored area, original order kept."""
    ds = make_dataset(tmp_path)
    path = next(p for p in sorted(ds.sam_masks.rglob("*")) if p.is_file())
    got = list(iter_filtered(path, FIX, (HEIGHT, WIDTH), "x.jpg"))
    assert [n for n, _ in got] == [0, 1, 2, 3]  # arr_4 and arr_5 are outside the filter
    np.testing.assert_array_equal(got[3][1].segmentation, mask_array(3))
    assert got[0][1].bbox == (10, 10, 50, 40)


def test_uses_stored_area(tmp_path: Path) -> None:
    """DAT-05: the stored `area` decides, not a recount."""
    path = tmp_path / "m.npz"
    seg = rect(0, 10, 0, 10, (20, 20))
    d = {"segmentation": seg, "area": 5000}  # a lie: only 100 pixels set
    arr = np.empty((), dtype=object)
    arr[()] = d
    save_npz(path, arr_0=arr)
    assert len(list(iter_filtered(path, AreaFilter(4000, 6000)))) == 1
    assert len(list(iter_filtered(path, AreaFilter(50, 150)))) == 0


def test_keys_sorted_numerically(tmp_path: Path) -> None:
    """DAT-03: arr_2 comes before arr_10."""
    path = tmp_path / "m.npz"
    members = {}
    for i in (10, 2, 1):
        arr = np.empty((), dtype=object)
        arr[()] = {"segmentation": rect(0, 5, 0, 5, (10, 10)), "area": i * 100}
        members[f"arr_{i}"] = arr
    save_npz(path, **members)
    nums = [n for n, _ in iter_filtered(path, AreaFilter(0, 10**6))]
    assert nums == [1, 2, 10]


def test_shape_mismatch_rejected(tmp_path: Path) -> None:
    """DAT-07: a mask file from another image is an error naming both sizes."""
    ds = make_dataset(tmp_path)
    path = next(p for p in sorted(ds.sam_masks.rglob("*")) if p.is_file())
    with pytest.raises(GuiError) as e:
        list(iter_filtered(path, FIX, (100, 100), "boul.jpg"))
    assert e.value.code == "shape_mismatch" and "boul.jpg" in e.value.message
    assert "200x150" in e.value.message and "100x100" in e.value.message


def _first_file(root: Path) -> Path:
    return next(p for p in sorted(root.rglob("*")) if p.is_file())


def test_lanes_partition_the_members(tmp_path: Path) -> None:
    """DAT-16: reading in lanes finds every mask exactly once, in the same numbers."""
    path = _first_file(make_dataset(tmp_path).sam_masks)
    everything = [n for n, _ in iter_filtered(path, AreaFilter(0, 10**9))]
    assert everything == [0, 1, 2, 3, 4, 5]
    for lanes in (2, 3, 4):
        got = sorted(
            n
            for k in range(lanes)
            for n, _ in iter_filtered(path, AreaFilter(0, 10**9), lane=(k, lanes))
        )
        assert got == everything


def test_parallel_load_equals_serial(tmp_path: Path) -> None:
    """The threaded loader gives the same masks, outlines and metadata as a single thread."""
    path = _first_file(make_dataset(tmp_path).sam_masks)
    args = (path, FIX, (HEIGHT, WIDTH), "x.jpg", (WIDTH, HEIGHT))
    serial = load_masks(*args, workers=1)
    assert serial == load_masks(*args, workers=4)
    assert [m.number for m in serial] == [0, 1, 2, 3]
    assert serial[0].meta["crop_box"] == (0, 0, WIDTH, HEIGHT)


def test_read_mask_reads_one_member(tmp_path: Path) -> None:
    """Pixels are re-read on demand instead of being kept in memory."""
    path = _first_file(make_dataset(tmp_path).sam_masks)
    for n in (0, 3, 5):
        np.testing.assert_array_equal(read_mask(path, n), mask_array(n))
    with pytest.raises(GuiError):
        read_mask(path, 99)
