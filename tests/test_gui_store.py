"""Annotation store and mask-file lookup (SAV-*, ANN-*, NAV-04, NAV-10, DAT-12)."""

import json
from pathlib import Path

import numpy as np
import pytest

from chasm.data.errors import DataError
from chasm.data.npz import load_npz, save_npz
from chasm.data.swpc import Annotation, Drawing, SamMask, ToolSelection
from chasm.gui.store import AnnotationStore, MaskFiles, legacy_name
from tests.gui_dataset import DRAWINGS, make_dataset, mask_array, mask_dict


def drawing(ds_root: Path, index: int) -> Drawing:
    name, year, _ = DRAWINGS[index]
    return Drawing.from_path(ds_root / "drawings" / year / name)


def ann(i: int = 0, **kw: object) -> Annotation:
    base: dict[str, object] = {"confidence": "3", "id": "7", "polarity": "+", "flagged": False}
    base.update(kw)
    return Annotation(mask_region=SamMask.from_dict(mask_dict(i), i), **base)  # type: ignore[arg-type]


def sel(
    infos: list[Annotation], true_chs: int | None = None, quality: str = "Good"
) -> ToolSelection:
    return ToolSelection(
        info=list(infos),
        sam_detected=len(infos),
        true_chs=len(infos) if true_chs is None else true_chs,
        all_detected=True,
        quality=quality,  # type: ignore[arg-type]
    )


def test_legacy_name_examples() -> None:
    """SAV-10 / Q2: the old name drops the last 4 characters of the first dotted segment."""
    assert legacy_name("boul_neutl_fd_20170101_0330.jpg") == "boul_neutl_fd_20170101_.npz"
    assert legacy_name("a/b/x_20170101_0330.v2.jpg") == "x_20170101_.npz"


def test_key_set_matches_published(tmp_path: Path) -> None:
    """SAV-07, ANN-03, SAV-04, SAV-06."""
    ds = make_dataset(tmp_path)
    store = AnnotationStore(ds.save_dir)
    npz, _ = store.save(drawing(tmp_path, 0), sel([ann(0, flagged=True), ann(1)], 3, "Bad"), 4.0)
    data = load_npz(npz)
    assert set(data) == {"info", "SAM Detected", "True CHs", "All Detected", "Quality"}
    assert int(data["SAM Detected"]) == 2 and int(data["True CHs"]) == 3
    assert data["All Detected"] == np.array(False) and str(data["Quality"]) == "Bad"
    first = data["info"][0]
    assert isinstance(first["confidence"], str) and isinstance(first["flagged"], bool)
    assert first["mask_region"]["segmentation"].dtype == bool
    assert npz.parent.name == "2017" and npz.name.startswith("DATA-boul_neutl_fd_20170101_0330")


def test_json_copy_and_time_accumulates(tmp_path: Path) -> None:
    """SAV-12, SAV-14, NAV-10: re-saving adds the seconds; no csv; no .part left."""
    ds = make_dataset(tmp_path)
    store = AnnotationStore(ds.save_dir)
    d = drawing(tmp_path, 0)
    _, js = store.save(d, sel([ann(0)]), 10.0)
    assert json.loads(js.read_text())["elapsed_seconds"] == 10.0
    _, js = store.save(d, sel([ann(0), ann(1)]), 5.5)
    doc = json.loads(js.read_text())
    assert doc["elapsed_seconds"] == 15.5 and len(doc["info"]) == 2
    assert doc["info"][0]["mask_region"]["segmentation"]["size"] == [150, 200]
    assert not list(ds.save_dir.rglob("*.part")) and not list(ds.save_dir.rglob("*.csv"))


def test_existing_fixture_annotation_is_done_and_loads(tmp_path: Path) -> None:
    """NAV-04, ANN-10."""
    ds = make_dataset(tmp_path)
    store = AnnotationStore(ds.save_dir)
    assert [store.is_done(drawing(tmp_path, i)) for i in range(3)] == [False, True, False]
    saved = store.load(drawing(tmp_path, 1))
    assert saved is not None and saved.elapsed_seconds == 12.5
    assert saved.selection.info[0].id == "87"


def test_legacy_name_counts_as_done(tmp_path: Path) -> None:
    """NAV-04, SAV-11: an annotation the old app wrote (flat, `<name[:-4]>.npz`) is done."""
    ds = make_dataset(tmp_path)
    legacy = ds.save_dir / "boul_neutl_fd_20240101_.npz"
    save_npz(
        legacy,
        **{"SAM Detected": np.array("0"), "True CHs": np.array("0")},
        info=np.empty(0, dtype=object),
    )
    store = AnnotationStore(ds.save_dir)
    assert store.is_done(drawing(tmp_path, 2))
    loaded = store.load(drawing(tmp_path, 2))
    assert loaded is not None and loaded.selection.true_chs == 0


def test_empty_id_allowed_but_confidence_checked(tmp_path: Path) -> None:
    """ERR-07 / decision 6."""
    ds = make_dataset(tmp_path)
    store = AnnotationStore(ds.save_dir)
    store.save(drawing(tmp_path, 0), sel([ann(0, id="")]), 0)  # ok
    with pytest.raises(DataError):
        store.save(drawing(tmp_path, 2), sel([ann(0, confidence="9")]), 0)
    assert not store.is_done(drawing(tmp_path, 2))


def test_no_ch_allows_empty_info(tmp_path: Path) -> None:
    """SCR-10: zero annotations is a valid saved state."""
    ds = make_dataset(tmp_path)
    store = AnnotationStore(ds.save_dir)
    npz, _ = store.save(drawing(tmp_path, 0), sel([], 0), 1)
    data = load_npz(npz)
    assert len(data["info"]) == 0 and int(data["SAM Detected"]) == 0
    assert bool(data["All Detected"]) is True
    assert store.is_done(drawing(tmp_path, 0))


# ------------------------------------------------------------------------- mask files


def test_mask_files_both_name_styles(tmp_path: Path) -> None:
    """DAT-08: published and CLI-output names (the shared `SAM_MASK_SUFFIXES`)."""
    root = tmp_path / "m"
    root.mkdir()
    for n in ("2017-01-01T03-30_SAMMask.npz", "x_20170102_0445-SAM_masks.npz", "README.md"):
        (root / n).write_bytes(b"")
    mf = MaskFiles(root)
    for name, want in (
        ("boul_neutl_fd_20170101_0330.jpg", "2017-01-01T03-30_SAMMask.npz"),
        ("boul_neutl_fd_20170102_0445.jpg", "x_20170102_0445-SAM_masks.npz"),
    ):
        found, warns = mf.find(Drawing.from_path(Path(name)))
        assert found is not None and found.name == want and not warns


def test_tie_prefers_same_time(tmp_path: Path) -> None:
    """DAT-12."""
    root = tmp_path / "m"
    root.mkdir()
    for n in ("2017-01-01T01-00_SAMMask.npz", "2017-01-01T03-30_SAMMask.npz"):
        (root / n).write_bytes(b"")
    found, warns = MaskFiles(root).find(Drawing.from_path(Path("boul_neutl_fd_20170101_0330.jpg")))
    assert found is not None and "03-30" in found.name and not warns


def test_tie_first_sorted_with_warning(tmp_path: Path) -> None:
    """DAT-12."""
    root = tmp_path / "m"
    root.mkdir()
    for n in ("2017-01-01T01-00_SAMMask.npz", "2017-01-01T02-00_SAMMask.npz"):
        (root / n).write_bytes(b"")
    found, warns = MaskFiles(root).find(Drawing.from_path(Path("boul_neutl_fd_20170101_0330.jpg")))
    assert found is not None and found.name.startswith("2017-01-01T01") and len(warns) == 1


def test_dir_name_does_not_hijack(tmp_path: Path) -> None:
    """DAT-11: only the file name is matched."""
    root = tmp_path / "20170101" / "m"
    root.mkdir(parents=True)
    (root / "other_20190505_SAMMask.npz").write_bytes(b"")
    found, _ = MaskFiles(tmp_path).find(Drawing.from_path(Path("boul_neutl_fd_20170101_0330.jpg")))
    assert found is None


def test_segmentation_is_bool_full_res(tmp_path: Path) -> None:
    """ERR-04."""
    ds = make_dataset(tmp_path)
    store = AnnotationStore(ds.save_dir)
    npz, _ = store.save(drawing(tmp_path, 0), sel([ann(3)]), 0)
    seg = load_npz(npz)["info"][0]["mask_region"]["segmentation"]
    np.testing.assert_array_equal(seg, mask_array(3))
