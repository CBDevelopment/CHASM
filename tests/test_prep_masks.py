"""prep.masks: disk detection, crop/scale/pad geometry, save layouts (synthetic drawings)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

from chasm.data.npz import load_npy
from chasm.data.sdo import read_mask
from chasm.prep import masks
from chasm.prep.errors import PrepError
from tests import prep_dataset as pd

R_O = 512 / 2.2


def _centroid(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())


def test_limb_radius() -> None:
    assert masks.limb_radius(512) == pytest.approx(232.727, abs=1e-3)
    assert masks.limb_radius(256) == pytest.approx(116.36, abs=1e-2)


def test_find_disk_on_a_drawn_circle() -> None:
    disk = masks.find_disk(pd.drawing_array())
    assert disk.cx == pytest.approx(pd.CENTER[0], abs=1.5)
    assert disk.cy == pytest.approx(pd.CENTER[1], abs=1.5)
    assert disk.r == pytest.approx(pd.RADIUS, abs=1.5)


def test_find_disk_off_centre_and_without_refinement() -> None:
    img = pd.drawing_array(center=(230, 140), radius=100)
    disk = masks.find_disk(img, masks.HoughParams(refine=False))
    assert (disk.cx, disk.cy, disk.r) == pytest.approx((230, 140, 100), abs=3)


def test_find_disk_blank_drawing_raises() -> None:
    blank = np.full((300, 400, 3), 255, dtype=np.uint8)
    with pytest.raises(PrepError, match="no solar disk"):
        masks.find_disk(blank)


def test_find_disk_shrinks_large_drawings() -> None:
    big = np.full((1200, 1600, 3), 255, dtype=np.uint8)
    import cv2

    cv2.circle(big, (800, 600), 440, (0, 0, 0), 6)
    disk = masks.find_disk(big, masks.HoughParams(work_size=800))
    assert (disk.cx, disk.cy, disk.r) == pytest.approx((800, 600, 440), abs=4)


def test_selection_lands_where_the_geometry_says() -> None:
    # a 30 x 40 block inside the disk, right of and above the centre
    seg = pd.rect((100, 130), (240, 280))
    disk = masks.Disk(float(pd.CENTER[0]), float(pd.CENTER[1]), float(pd.RADIUS))
    mask = masks.selections_to_mask(pd.annotation(seg), disk)
    assert mask.shape == (512, 512) and mask.dtype == np.uint8
    assert set(np.unique(mask)) == {0, 1}
    k = R_O / pd.RADIUS
    cx, cy = _centroid(mask)
    assert cx == pytest.approx(256 + (259.5 - pd.CENTER[0]) * k, abs=1.5)
    assert cy == pytest.approx(256 + (114.5 - pd.CENTER[1]) * k, abs=1.5)
    assert mask.sum() == pytest.approx(30 * 40 * k * k, rel=0.03)


def test_disk_fills_the_frame_with_padding() -> None:
    # a selection covering the whole square: the frame is the 465 px square plus 0.1 R padding
    seg = np.ones((pd.HEIGHT, pd.WIDTH), dtype=bool)
    disk = masks.Disk(200.0, 150.0, 110.0)
    mask = masks.selections_to_mask(pd.annotation(seg), disk)
    ys, xs = np.nonzero(mask)
    assert xs.min() == ys.min() == 23 and xs.max() == ys.max() == 487
    assert mask[:23].sum() == 0 and mask[:, 488:].sum() == 0


def test_selections_are_or_merged_and_cropped_to_the_square() -> None:
    disk = masks.Disk(200.0, 150.0, 110.0)
    a = pd.rect((120, 140), (150, 170))
    b = pd.rect((160, 180), (210, 230))
    outside = pd.rect((0, 30), (0, 60))  # drawing corner, outside [90, 310] x [40, 260]
    both = masks.selections_to_mask(pd.annotation(a, b), disk)
    only_a = masks.selections_to_mask(pd.annotation(a), disk)
    only_b = masks.selections_to_mask(pd.annotation(b), disk)
    assert np.array_equal(both, only_a | only_b)
    assert both.sum() == only_a.sum() + only_b.sum()
    with_corner = masks.selections_to_mask(pd.annotation(a, b, outside), disk)
    assert np.array_equal(with_corner, both)


def test_flagged_selections_included_by_default() -> None:
    disk = masks.Disk(200.0, 150.0, 110.0)
    a = pd.rect((120, 140), (150, 170))
    b = pd.rect((160, 180), (210, 230))
    ann = pd.annotation(a, b, flagged=(False, True))
    assert (
        masks.selections_to_mask(ann, disk).sum()
        > masks.selections_to_mask(ann, disk, include_flagged=False).sum()
    )
    only_flagged = pd.annotation(b, flagged=(True,))
    assert masks.selections_to_mask(only_flagged, disk, include_flagged=False).sum() == 0


def test_empty_annotation_gives_an_empty_mask() -> None:
    mask = masks.selections_to_mask(pd.annotation(), masks.Disk(200.0, 150.0, 110.0))
    assert mask.shape == (512, 512) and mask.sum() == 0


def test_crop_square_zero_pads_outside_the_drawing() -> None:
    mask = np.ones((50, 60), dtype=bool)
    crop = masks.crop_square(mask, masks.Disk(10.0, 10.0, 20.0))  # square [-10, 30]^2
    assert crop.shape == (40, 40)
    assert crop[:10].sum() == 0 and crop[:, :10].sum() == 0
    assert crop[10:, 10:].all()


def test_other_output_sizes_scale() -> None:
    seg = np.ones((pd.HEIGHT, pd.WIDTH), dtype=bool)
    mask = masks.selections_to_mask(pd.annotation(seg), masks.Disk(200.0, 150.0, 110.0), size=128)
    assert mask.shape == (128, 128)
    ys, _ = np.nonzero(mask)
    assert ys.max() - ys.min() + 1 == round(128 / 1.1)


def test_mismatched_selection_sizes_raise() -> None:
    ann = pd.annotation(pd.rect((0, 5), (0, 5)), np.ones((10, 10), dtype=bool))
    with pytest.raises(PrepError, match="differ in size"):
        masks.merge_selections(ann)


def test_build_mask_from_files(tmp_path: Path) -> None:
    drawing = pd.write_drawing(tmp_path / "drawings", "2017-01-02")
    seg = pd.rect((100, 130), (240, 280))
    ann = pd.write_annotation(tmp_path / "sel", drawing, pd.annotation(seg))
    built = masks.build_mask(drawing, ann)
    assert built.disk.r == pytest.approx(pd.RADIUS, abs=1.5)
    expected = masks.selections_to_mask(
        pd.annotation(seg), masks.Disk(float(pd.CENTER[0]), float(pd.CENTER[1]), float(pd.RADIUS))
    )
    inter = (built.mask.astype(bool) & expected.astype(bool)).sum()
    assert inter / (built.mask.astype(bool) | expected.astype(bool)).sum() > 0.93


def test_build_mask_rejects_annotation_of_another_size(tmp_path: Path) -> None:
    drawing = pd.write_drawing(tmp_path / "drawings", "2017-01-02")
    small = np.ones((10, 10), dtype=bool)
    ann = pd.write_annotation(tmp_path / "sel", drawing, pd.annotation(small))
    with pytest.raises(PrepError, match="annotation is"):
        masks.build_mask(drawing, ann)


def test_build_mask_unreadable_drawing(tmp_path: Path) -> None:
    bad = tmp_path / "boul_neutl_fd_20170102_0330.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(PrepError, match="cannot read drawing"):
        masks.build_mask(bad, bad)


def test_save_mask_layouts_and_atomicity(tmp_path: Path) -> None:
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[10:20, 10:20] = 1
    plain = masks.save_mask(tmp_path / "a" / "2017-01-02.npy", mask)
    zen = masks.save_mask(tmp_path / "a" / "z.npy", mask, zenodo_layout=True)
    assert [p.name for p in plain.parent.iterdir() if p.name.endswith(".part")] == []
    raw = load_npy(plain)
    assert raw.shape == (512, 512) and raw.dtype == np.uint8
    raw_z = load_npy(zen)
    assert raw_z.shape == (512, 512, 1) and raw_z.dtype == np.int16
    assert np.array_equal(read_mask(plain), read_mask(zen))
