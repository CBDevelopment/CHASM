"""Our tool-selection files must be structurally identical to the published Zenodo ones.

Checked: member names, array dtypes/shapes, dict key order inside `info` entries and Python/numpy
value types. Order of the npz members is not compared: the published files themselves use two
orders (1081 vs 365 files) and `np.load` is keyed.
"""

import io
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.lib import format as npf

from chasm.data.npz import load_npz
from chasm.data.swpc import (
    Annotation,
    Drawing,
    SamMask,
    ToolSelection,
    ToolSelectionStore,
    read_tool_selection,
)

PUBLISHED_KEYS = {"info", "SAM Detected", "True CHs", "All Detected", "Quality"}
ENTRY_KEY_ORDER = ["mask_region", "id", "confidence", "polarity", "flagged"]
SAM_KEY_ORDER = [
    "segmentation",
    "area",
    "bbox",
    "predicted_iou",
    "point_coords",
    "stability_score",
    "crop_box",
]


def member_header(path: Path, member: str) -> tuple[tuple[int, ...], str]:
    with zipfile.ZipFile(path) as zf, zf.open(f"{member}.npy") as fh:
        buf = io.BytesIO(fh.read())
    version = npf.read_magic(buf)
    read = npf.read_array_header_1_0 if version == (1, 0) else npf.read_array_header_2_0
    shape, _fortran, dtype = read(buf)
    return shape, str(dtype)


def signature(value: Any) -> Any:
    """Type signature that keeps dict key order, array dtype/shape and scalar types."""
    if isinstance(value, np.ndarray):
        if value.dtype != object:
            return ("ndarray", str(value.dtype), value.shape)
        return ("object-array", value.shape, [signature(v) for v in value.ravel()])
    if isinstance(value, dict):
        return ("dict", [(k, signature(v)) for k, v in value.items()])
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, [signature(v) for v in value])
    return (type(value).__name__,)


def _full_mask(i: int) -> dict[str, Any]:
    seg = np.zeros((20, 30), dtype=bool)
    seg[2 + i : 8 + i, 3:10] = True
    return {
        "segmentation": seg,
        "area": int(seg.sum()),
        "bbox": [3, 2 + i, 7, 6],
        "predicted_iou": 0.97,
        "point_coords": [[5.5, 4.5]],
        "stability_score": 0.98,
        "crop_box": [0, 0, 30, 20],
    }


def _annotation(i: int, *, derived: bool = False) -> Annotation:
    if derived:
        seg = _full_mask(i)["segmentation"]
        region: Any = {"segmentation": seg, "area": np.int32(seg.sum())}
    else:
        region = SamMask.from_dict(_full_mask(i), i)
    return Annotation(
        mask_region=region, confidence="3", id=str(80 + i), flagged=False, polarity="-"
    )


def _save(tmp_path: Path, annotations: list[Annotation]) -> Path:
    drawing = Drawing.from_path(Path("boul_neutl_fd_20170101_0330.jpg"))
    selection = ToolSelection(
        info=annotations,
        sam_detected=len(annotations),
        true_chs=len(annotations),
        all_detected=True,
        quality="Good",
    )
    return ToolSelectionStore(tmp_path).save(drawing, selection)


def test_published_members_headers_and_types(tmp_path: Path) -> None:
    path = _save(tmp_path, [_annotation(0), _annotation(1, derived=True)])
    assert path.name == "DATA-boul_neutl_fd_20170101_0330.npz"
    with zipfile.ZipFile(path) as zf:
        assert {n.removesuffix(".npy") for n in zf.namelist()} == PUBLISHED_KEYS
    assert member_header(path, "info") == ((2,), "object")
    assert member_header(path, "SAM Detected") == ((), "int64")
    assert member_header(path, "True CHs") == ((), "int64")
    assert member_header(path, "All Detected") == ((), "bool")
    assert member_header(path, "Quality")[0] == ()
    assert member_header(path, "Quality")[1].startswith("<U")


def test_entry_key_order_and_value_types(tmp_path: Path) -> None:
    got = load_npz(_save(tmp_path, [_annotation(0), _annotation(1, derived=True)]))
    full, derived = list(got["info"])
    assert list(full) == ENTRY_KEY_ORDER == list(derived)
    assert list(full["mask_region"]) == SAM_KEY_ORDER
    assert list(derived["mask_region"]) == ["segmentation", "area"]
    assert isinstance(derived["mask_region"]["area"], np.int32)
    assert full["mask_region"]["segmentation"].dtype == bool
    for entry in (full, derived):
        assert type(entry["id"]) is str and type(entry["confidence"]) is str
        assert type(entry["polarity"]) is str and type(entry["flagged"]) is bool


def test_empty_selection_is_an_empty_float_array(tmp_path: Path) -> None:
    """Published files with no CHs store `np.array([])` (float64), not an object array."""
    path = _save(tmp_path, [])
    assert member_header(path, "info") == ((0,), "float64")
    assert read_tool_selection(path).info == []


@pytest.mark.skipif(
    not os.environ.get("CHASM_SAMPLE_DIR"), reason="set CHASM_SAMPLE_DIR to a Zenodo sample"
)
def test_real_files_resave_with_identical_structure(tmp_path: Path) -> None:
    """Re-save every 12th published file and compare its structure with the original."""
    real = sorted((Path(os.environ["CHASM_SAMPLE_DIR"]) / "tool_selections").rglob("DATA-*.npz"))
    assert real, "no published annotation files found"
    store = ToolSelectionStore(tmp_path)
    for original in real[::12]:
        drawing = Drawing.from_path(
            Path(original.name.removeprefix("DATA-").replace(".npz", ".jpg"))
        )
        saved = store.save(drawing, read_tool_selection(original))
        a, b = load_npz(original), load_npz(saved)
        assert set(a) == set(b) == PUBLISHED_KEYS, original.name
        for key in PUBLISHED_KEYS:
            assert member_header(original, key) == member_header(saved, key), (original.name, key)
            assert signature(a[key]) == signature(b[key]), (original.name, key)
