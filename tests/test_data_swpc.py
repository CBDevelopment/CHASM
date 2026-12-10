import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from chasm.data import rle
from chasm.data.errors import DataError
from chasm.data.npz import load_npz, save_npz
from chasm.data.swpc import (
    Annotation,
    Drawing,
    DrawingsDataset,
    SamMask,
    SamMaskIndex,
    Study,
    ToolSelection,
    ToolSelectionStore,
    load_sam_masks,
)

H, W = 40, 60
D1 = "boul_neutl_fd_20170101_0330.jpg"
D2 = "boul_neutl_fd_20240101_0945.jpg"
D3 = "boul_neutl_fd_20240102_0600.jpg"


def _mask_dict(area_rows: int, col: int = 0) -> dict[str, Any]:
    seg = np.zeros((H, W), dtype=bool)
    seg[:area_rows, col : col + 10] = True
    return {
        "segmentation": seg,
        "area": int(seg.sum()),
        "bbox": [col, 0, 10, area_rows],
        "predicted_iou": 0.9,
        "point_coords": [[1.0, 2.0]],
        "stability_score": 0.95,
        "crop_box": [0, 0, W, H],
    }


def _write_masks(path: Path, dicts: list[dict[str, Any]]) -> None:
    save_npz(path, **{f"arr_{i}": np.array(d, dtype=object) for i, d in enumerate(dicts)})


@pytest.fixture
def study_root(tmp_path: Path) -> Path:
    """The published layout in miniature: 3 drawings (2017, 2024), both mask naming schemes."""
    for year, name in ((2017, D1), (2024, D2), (2024, D3)):
        folder = tmp_path / "drawings" / str(year)
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (W, H), (200, 10, 10)).save(folder / name)
    # areas 40, 200, 400, 20 -> a filter of 100..500 keeps the middle two
    dicts = [_mask_dict(4), _mask_dict(20), _mask_dict(40, 20), _mask_dict(2)]
    _write_masks(tmp_path / "sam_masks" / "2017" / "2017-01-01T03-30_SAMMask.npz", dicts)
    _write_masks(
        tmp_path / "sam_masks" / "2024" / "boul_neutl_fd_20240101_0945-SAM_masks.npz", dicts
    )
    return tmp_path


def _selection(n: int = 2, **kw: Any) -> ToolSelection:
    info = [
        Annotation(
            mask_region=SamMask.from_dict(_mask_dict(20 + i, i * 12), i),
            confidence="3",
            id=str(80 + i),
            flagged=bool(i % 2),
            polarity="+" if i % 2 == 0 else "-",
        )
        for i in range(n)
    ]
    base: dict[str, Any] = {
        "info": info,
        "sam_detected": n,
        "true_chs": n,
        "all_detected": False,
        "quality": "Good",
    }
    return ToolSelection(**{**base, **kw})


# ------------------------------------------------------------------------------- drawings


def test_drawings_sorted_by_date_then_time_and_recursive(study_root: Path) -> None:
    ds = DrawingsDataset(study_root / "drawings")
    assert len(ds) == 3
    assert [d.name for d in ds] == [D1, D2, D3]
    d = ds[1]
    assert (d.year, d.date, d.time) == (2024, "2024-01-01", datetime(2024, 1, 1, 9, 45))


def test_drawings_image_and_size(study_root: Path) -> None:
    ds = DrawingsDataset(study_root / "drawings")
    assert ds.size(0) == (W, H)
    img = ds.image(0)
    assert img.mode == "RGB" and img.size == (W, H)


def test_drawings_empty_or_missing_root(tmp_path: Path) -> None:
    assert len(DrawingsDataset(tmp_path / "nope")) == 0


def test_drawings_unreadable_image_raises_data_error(tmp_path: Path) -> None:
    (tmp_path / D1).write_bytes(b"not an image")
    ds = DrawingsDataset(tmp_path)
    with pytest.raises(DataError):
        ds.image(0)
    with pytest.raises(DataError):
        ds.size(0)


def test_drawing_from_non_standard_name(tmp_path: Path) -> None:
    d = Drawing.from_path(tmp_path / "2019-05-06_scan.png")
    assert (d.year, d.date, d.time) == (2019, "2019-05-06", None)


# --------------------------------------------------------------------------------- masks


def test_load_sam_masks_filters_by_area_and_keeps_index(study_root: Path) -> None:
    path = study_root / "sam_masks" / "2017" / "2017-01-01T03-30_SAMMask.npz"
    masks = load_sam_masks(path, min_area=100, max_area=500)
    assert [m.index for m in masks] == [1, 2]
    assert [m.area for m in masks] == [200, 400]
    assert masks[0].segmentation.shape == (H, W) and masks[0].segmentation.dtype == bool
    assert masks[0].bbox == (0, 0, 10, 20) and masks[0].predicted_iou == 0.9
    assert masks[0].point_coords == [[1.0, 2.0]] and masks[0].crop_box == (0, 0, W, H)


def test_load_sam_masks_defaults_use_old_gui_filter(study_root: Path) -> None:
    path = study_root / "sam_masks" / "2017" / "2017-01-01T03-30_SAMMask.npz"
    assert load_sam_masks(path) == []  # all test masks are below 5000 px


def test_load_sam_masks_numeric_member_order(tmp_path: Path) -> None:
    dicts = [_mask_dict(10 + i) for i in range(12)]  # arr_10, arr_11 sort after arr_9 numerically
    _write_masks(tmp_path / "m.npz", dicts)
    masks = load_sam_masks(tmp_path / "m.npz", min_area=1)
    assert [m.index for m in masks] == list(range(12))
    assert [m.area for m in masks] == [d["area"] for d in dicts]


def test_load_sam_masks_skips_members_without_segmentation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    save_npz(
        tmp_path / "m.npz",
        arr_0=np.array({"area": 9000}, dtype=object),
        arr_1=np.array(_mask_dict(30), dtype=object),
    )
    with caplog.at_level(logging.WARNING):
        masks = load_sam_masks(tmp_path / "m.npz", min_area=1)
    assert [m.index for m in masks] == [1]
    assert "arr_0" in caplog.text


def test_sam_mask_index_matches_both_naming_schemes(study_root: Path) -> None:
    idx = SamMaskIndex(study_root / "sam_masks")
    assert len(idx) == 2
    assert idx.find(D1) == study_root / "sam_masks/2017/2017-01-01T03-30_SAMMask.npz"
    assert idx.find(D2) is not None and idx.find(D2).name.endswith("-SAM_masks.npz")  # type: ignore[union-attr]
    assert idx.find(D3) is None
    assert idx.load(D3) == []
    assert len(idx.load(D1, min_area=100, max_area=500)) == 2


# ----------------------------------------------------------------------------- annotations


def test_path_for_uses_year_folder_and_published_name(tmp_path: Path) -> None:
    store = ToolSelectionStore(tmp_path)
    assert store.path_for(D2) == tmp_path / "2024" / "DATA-boul_neutl_fd_20240101_0945.npz"


def test_save_writes_published_schema(tmp_path: Path) -> None:
    store = ToolSelectionStore(tmp_path)
    path = store.save(D2, _selection(2))
    raw = load_npz(path)
    assert set(raw) == {"info", "SAM Detected", "True CHs", "All Detected", "Quality"}
    assert raw["info"].dtype == object and raw["info"].shape == (2,)
    first = raw["info"][0]
    assert set(first) == {"mask_region", "confidence", "id", "polarity", "flagged"}
    assert first["confidence"] == "3" and first["id"] == "80" and first["flagged"] is False
    assert isinstance(first["flagged"], bool) and isinstance(first["id"], str)
    assert first["mask_region"]["segmentation"].dtype == bool
    assert raw["SAM Detected"].item() == 2 and raw["True CHs"].item() == 2
    assert raw["All Detected"].item() is True  # derived: sam_detected == true_chs
    assert str(raw["Quality"]) == "Good"


def test_all_detected_is_derived_not_trusted(tmp_path: Path) -> None:
    store = ToolSelectionStore(tmp_path)
    path = store.save(D2, _selection(2, sam_detected=2, true_chs=3, all_detected=True))
    assert load_npz(path)["All Detected"].item() is False


def test_save_load_roundtrip_equal_arrays(tmp_path: Path) -> None:
    store = ToolSelectionStore(tmp_path)
    original = _selection(3, quality="Bad")
    store.save(D2, original)
    back = store.load(D2)
    assert back is not None
    assert back.quality == "Bad" and back.skipped_entries == 0
    assert (back.sam_detected, back.true_chs) == (3, 3)
    assert [(a.id, a.confidence, a.polarity, a.flagged) for a in back.info] == [
        (a.id, a.confidence, a.polarity, a.flagged) for a in original.info
    ]
    for a, b in zip(original.info, back.info, strict=True):
        assert isinstance(a.mask_region, SamMask) and isinstance(b.mask_region, dict)
        assert np.array_equal(a.mask_region.segmentation, b.mask_region["segmentation"])
        assert b.mask_region["area"] == a.mask_region.area


def test_save_writes_json_copy_with_rle(tmp_path: Path) -> None:
    store = ToolSelectionStore(tmp_path)
    sel = _selection(2)
    npz_path = store.save(D2, sel)
    json_path = npz_path.with_suffix(".json")
    assert json_path.name == "DATA-boul_neutl_fd_20240101_0945.json"
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    assert doc["Quality"] == "Good" and doc["All Detected"] is True and doc["True CHs"] == 2
    entry = doc["info"][1]
    assert (entry["id"], entry["confidence"], entry["polarity"], entry["flagged"]) == (
        "81",
        "3",
        "-",
        True,
    )
    seg = entry["mask_region"]["segmentation"]
    assert seg["size"] == [H, W]
    assert isinstance(sel.info[1].mask_region, SamMask)
    assert np.array_equal(rle.decode(seg), sel.info[1].mask_region.segmentation)
    assert entry["mask_region"]["bbox"] == [12, 0, 10, 21]
    assert len(json_path.read_bytes()) < 20_000  # RLE, not raw pixels


def test_save_is_atomic_and_leaves_no_part_files(tmp_path: Path) -> None:
    store = ToolSelectionStore(tmp_path)
    store.save(D2, _selection(1))
    store.save(D2, _selection(2))  # overwrite
    assert not list(tmp_path.rglob("*.part"))
    loaded = store.load(D2)
    assert loaded is not None and len(loaded.info) == 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"confidence": "5"}, "confidence"),
        ({"confidence": 3}, "confidence"),
        ({"polarity": "x"}, "polarity"),
    ],
)
def test_save_rejects_invalid_annotation(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    ann = _selection(1).info[0]
    bad = Annotation(**{**ann.__dict__, **change})
    assert message in " ".join(bad.validate())
    with pytest.raises(DataError, match=message):
        ToolSelectionStore(tmp_path).save(D2, _selection(1, info=[bad]))
    assert not list(tmp_path.rglob("DATA-*"))


def test_save_rejects_bad_quality_and_missing_segmentation(tmp_path: Path) -> None:
    store = ToolSelectionStore(tmp_path)
    with pytest.raises(DataError, match="quality"):
        store.save(D2, _selection(1, quality="Meh"))
    empty = Annotation(mask_region={"area": 3}, confidence="1", id="1")
    assert empty.validate() == ["mask has no segmentation"]
    with pytest.raises(DataError, match="segmentation"):
        store.save(D2, _selection(1, info=[empty]))


def test_exists_and_find_by_date_in_any_folder(tmp_path: Path) -> None:
    stray = tmp_path / "elsewhere" / "DATA-boul_neutl_fd_20240101_0945.npz"
    save_npz(stray, info=np.empty(0, dtype=object))
    store = ToolSelectionStore(tmp_path)
    assert store.exists(D2) and store.find(D2) == stray
    assert not store.exists(D3)
    assert store.load(D3) is None


def test_load_skips_entries_with_none_mask(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    good = {
        "mask_region": _mask_dict(20),
        "id": "7",
        "confidence": "2",
        "polarity": "-",
        "flagged": False,
    }
    no_region = {
        "mask_region": None,
        "id": "8",
        "confidence": "1",
        "polarity": "+",
        "flagged": False,
    }
    no_seg = {
        "mask_region": {"area": 5, "segmentation": None},
        "id": "9",
        "confidence": "1",
        "polarity": "+",
        "flagged": False,
    }
    info = np.empty(3, dtype=object)
    info[:] = [good, no_region, no_seg]
    path = tmp_path / "2024" / "DATA-boul_neutl_fd_20240101_0945.npz"
    save_npz(
        path,
        info=info,
        **{
            "SAM Detected": np.array(3),
            "True CHs": np.array(3),
            "All Detected": np.array(True),
            "Quality": np.array("Good"),
        },
    )
    with caplog.at_level(logging.WARNING):
        sel = ToolSelectionStore(tmp_path).load(D2)
    assert sel is not None and sel.skipped_entries == 2
    assert [a.id for a in sel.info] == ["7"]
    assert "skipped 2 entries" in caplog.text


def test_load_file_with_no_entries(tmp_path: Path) -> None:
    path = tmp_path / "2024" / "DATA-boul_neutl_fd_20240101_0945.npz"
    save_npz(
        path,
        info=np.empty(0, dtype=object),
        **{
            "SAM Detected": np.array(0),
            "True CHs": np.array(0),
            "All Detected": np.array(True),
            "Quality": np.array("Bad"),
        },
    )
    sel = ToolSelectionStore(tmp_path).load(D2)
    assert sel is not None and sel.info == [] and sel.quality == "Bad"


def test_load_tolerates_int_confidence_and_id(tmp_path: Path) -> None:
    entry = {
        "mask_region": _mask_dict(20),
        "id": 12,
        "confidence": 4,
        "polarity": "+",
        "flagged": 0,
    }
    info = np.empty(1, dtype=object)
    info[:] = [entry]
    save_npz(tmp_path / "DATA-boul_neutl_fd_20240101_0945.npz", info=info)
    sel = ToolSelectionStore(tmp_path).load(D2)
    assert sel is not None
    assert (sel.info[0].id, sel.info[0].confidence, sel.info[0].flagged) == ("12", "4", False)


def test_load_file_without_info_is_data_error(tmp_path: Path) -> None:
    save_npz(tmp_path / "DATA-boul_neutl_fd_20240101_0945.npz", Quality=np.array("Good"))
    with pytest.raises(DataError, match="info"):
        ToolSelectionStore(tmp_path).load(D2)


# ------------------------------------------------------------------------------------ study


def test_study_items_match_by_date(study_root: Path) -> None:
    study = Study(study_root / "drawings", study_root / "sam_masks", study_root / "tool_selections")
    study.selections.save(D2, _selection(1))
    rows = {d.name: (m, s) for d, m, s in study.items()}
    assert rows[D1][0] is not None and rows[D1][1] is None
    assert rows[D2][0] is not None and rows[D2][1] is not None
    assert rows[D3] == (None, None)
    assert len(study) == 3


def test_next_unannotated(study_root: Path) -> None:
    study = Study(study_root / "drawings", study_root / "sam_masks", study_root / "tool_selections")
    assert study.next_unannotated() == 0
    study.selections.save(D1, _selection(1))
    assert study.next_unannotated() == 1
    study.selections.save(D2, _selection(1))
    assert study.next_unannotated(0) == 2
    assert study.next_unannotated(3) is None
    study.selections.save(D3, _selection(1))
    assert study.next_unannotated() is None


# ----------------------------------------------------------------- real-sample smoke test


@pytest.mark.skipif(
    not os.environ.get("CHASM_SAMPLE_DIR"), reason="set CHASM_SAMPLE_DIR to a Zenodo sample"
)
def test_real_samples_load_and_roundtrip(tmp_path: Path) -> None:
    root = Path(os.environ["CHASM_SAMPLE_DIR"])
    study = Study(root / "drawings", root / "sam_masks", root / "tool_selections")
    checked = 0
    for drawing, mask_path, sel_path in study.items():
        if mask_path is not None:
            assert len(load_sam_masks(mask_path)) > 0
            checked += 1
        if sel_path is not None:
            original = study.selections.load(drawing)
            assert original is not None
            out = ToolSelectionStore(tmp_path)
            for a in original.info:
                a2 = Annotation(**{**a.__dict__, "mask_region": a.mask_region})
                assert a2.validate() == []
            out.save(drawing, original)
            back = out.load(drawing)
            assert back is not None and len(back.info) == len(original.info)
            for x, y in zip(original.info, back.info, strict=True):
                assert isinstance(x.mask_region, dict) and isinstance(y.mask_region, dict)
                assert np.array_equal(x.mask_region["segmentation"], y.mask_region["segmentation"])
            checked += 1
    assert checked > 0


def test_empty_id_is_a_warning_not_an_error(tmp_path: Path) -> None:
    """Decision 6: an empty id warns the labeler but never blocks a save."""
    ann = Annotation(**{**_selection(1).info[0].__dict__, "id": "  "})
    assert ann.validate() == []
    assert ann.warnings() == ["id is empty"]
    assert _selection(1).info[0].warnings() == []


def test_all_three_mask_name_styles_are_indexed(tmp_path: Path) -> None:
    """DAT-08: published, `chasm sam` and older-script names all resolve by date."""
    root = tmp_path / "masks"
    root.mkdir()
    for name in (
        "2017-01-01T03-30_SAMMask.npz",
        "boul_neutl_fd_20170102_0445-SAM_masks.npz",
        "boul_neutl_fd_20170103_0500-masks.npz",
    ):
        (root / name).write_bytes(b"")
    index = SamMaskIndex(root)
    for date in ("2017-01-01", "2017-01-02", "2017-01-03"):
        assert index.find(date) is not None


def _rotated_drawing(path: Path, orientation: int) -> None:
    """A 60x40 landscape-pixel JPEG carrying an EXIF orientation tag."""
    im = Image.new("RGB", (60, 40), (250, 250, 250))
    im.paste((200, 30, 30), (0, 0, 10, 10))  # red marker in the stored top-left corner
    exif = Image.Exif()
    exif[274] = orientation
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "JPEG", exif=exif)


@pytest.mark.parametrize(("orientation", "expected"), [(1, (60, 40)), (6, (40, 60)), (8, (40, 60))])
def test_exif_orientation_is_applied_like_sam_saw_it(
    tmp_path: Path, orientation: int, expected: tuple[int, int]
) -> None:
    """A rotated drawing's size and pixels follow `cv2.imread`, which its SAM masks follow."""
    _rotated_drawing(tmp_path / "2022" / "boul_neutl_fd_20220323_0721.jpg", orientation)
    ds = DrawingsDataset(tmp_path)
    assert ds.size(0) == expected
    assert ds.image(0).size == expected
