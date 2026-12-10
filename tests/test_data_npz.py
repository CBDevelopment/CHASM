import pickle
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chasm.data.errors import DataError
from chasm.data.npz import UnsafePickleError, load_npz, save_npz


def test_roundtrip_plain_arrays(tmp_path: Path) -> None:
    a = np.arange(12).reshape(3, 4)
    save_npz(tmp_path / "x.npz", a=a, flag=np.array(True))
    out = load_npz(tmp_path / "x.npz")
    assert set(out) == {"a", "flag"}
    assert np.array_equal(out["a"], a)


def test_roundtrip_pickled_dict_is_unwrapped(tmp_path: Path) -> None:
    mask = np.zeros((5, 6), dtype=bool)
    mask[1:3, 2:4] = True
    obj = {"segmentation": mask, "area": 4, "bbox": [2, 1, 2, 2], "name": "x"}
    save_npz(tmp_path / "x.npz", arr_0=np.array(obj, dtype=object))
    got = load_npz(tmp_path / "x.npz")["arr_0"]
    assert isinstance(got, dict)
    assert got["area"] == 4 and got["name"] == "x"
    assert np.array_equal(got["segmentation"], mask)


def test_roundtrip_list_of_dicts(tmp_path: Path) -> None:
    items = [{"id": "1", "n": np.int64(3)}, {"id": "2", "n": np.float64(0.5)}]
    arr = np.empty(len(items), dtype=object)
    arr[:] = items
    save_npz(tmp_path / "x.npz", annotations=arr)
    got = load_npz(tmp_path / "x.npz")["annotations"]
    assert [d["id"] for d in got] == ["1", "2"]


def test_save_creates_folders_and_leaves_no_part_file(tmp_path: Path) -> None:
    target = save_npz(tmp_path / "a" / "b" / "x.npz", v=np.zeros(2))
    assert target.exists()
    assert not list(tmp_path.rglob("*.part"))


def test_save_failure_leaves_no_partial_and_keeps_old_file(tmp_path: Path) -> None:
    path = tmp_path / "x.npz"
    save_npz(path, v=np.ones(2))

    class Boom:
        def __reduce__(self) -> Any:
            raise RuntimeError("cannot pickle")

    with pytest.raises(RuntimeError):
        save_npz(path, v=np.array(Boom(), dtype=object))
    assert not list(tmp_path.glob("*.part"))
    assert np.array_equal(load_npz(path)["v"], np.ones(2))


def _evil_npz(path: Path, payload: object) -> None:
    """An .npz whose object member unpickles `payload` (a __reduce__ trick), built by hand."""
    good = path.with_name("good.npz")
    save_npz(good, arr_0=np.array({"k": 1}, dtype=object))
    with zipfile.ZipFile(good) as zf:
        raw = zf.read("arr_0.npy")
    header_end = raw.index(b"\n") + 1  # v1 header ends with a newline
    evil = raw[:header_end] + pickle.dumps(payload)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("arr_0.npy", evil)


class _RunsCode:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> Any:
        code = f"open({str(self.marker)!r}, 'w').write('pwned')"
        return (exec, (code,))


class _RunsSubprocess:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> Any:
        return (subprocess.call, ([sys.executable, "-c", f"open({str(self.marker)!r},'w')"],))


@pytest.mark.parametrize("payload_cls", [_RunsCode, _RunsSubprocess])
def test_malicious_pickle_is_refused_without_executing(
    tmp_path: Path, payload_cls: type[Any]
) -> None:
    marker = tmp_path / "marker.txt"
    _evil_npz(tmp_path / "evil.npz", payload_cls(marker))
    with pytest.raises(UnsafePickleError, match="blocked global"):
        load_npz(tmp_path / "evil.npz")
    assert not marker.exists()


def test_unsafe_pickle_error_is_a_data_error() -> None:
    assert issubclass(UnsafePickleError, DataError)


def test_missing_and_corrupt_files_raise_data_error(tmp_path: Path) -> None:
    with pytest.raises(DataError):
        load_npz(tmp_path / "nope.npz")
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a zip")
    with pytest.raises(DataError):
        load_npz(bad)


# ---- check_sam_mask_file -----------------------------------------------------------------


def _mask(shape: tuple[int, int] = (4, 4), **over: Any) -> Any:
    seg = np.zeros(shape, dtype=bool)
    seg[0, 0] = True
    return np.array({"segmentation": seg, "area": 1, **over}, dtype=object)


def test_check_sam_mask_file_counts_masks(tmp_path: Path) -> None:
    from chasm.data.swpc import check_sam_mask_file

    save_npz(tmp_path / "ok.npz", arr_0=_mask(), arr_1=_mask())
    assert check_sam_mask_file(tmp_path / "ok.npz") == 2
    save_npz(tmp_path / "none.npz")
    assert check_sam_mask_file(tmp_path / "none.npz") == 0


@pytest.mark.parametrize(
    ("members", "message"),
    [
        ({"arr_0": np.ones(3)}, "not a mask dict"),
        ({"arr_0": _mask(segmentation=np.zeros(4, dtype=bool))}, "2-D boolean"),
        ({"arr_0": _mask(segmentation=np.zeros((4, 4), dtype=np.uint8))}, "2-D boolean"),
        ({"arr_0": np.array({"segmentation": np.zeros((2, 2), bool)}, dtype=object)}, "no area"),
        ({"arr_0": _mask((4, 4)), "arr_1": _mask((5, 5))}, "the others are"),
    ],
)
def test_check_sam_mask_file_rejects_malformed(
    tmp_path: Path, members: dict[str, Any], message: str
) -> None:
    from chasm.data.swpc import check_sam_mask_file

    save_npz(tmp_path / "bad.npz", **members)
    with pytest.raises(DataError, match=message):
        check_sam_mask_file(tmp_path / "bad.npz")


def test_check_sam_mask_file_refuses_hostile_pickles(tmp_path: Path) -> None:
    from chasm.data.swpc import check_sam_mask_file

    marker = tmp_path / "marker.txt"
    _evil_npz(tmp_path / "evil.npz", _RunsCode(marker))
    with pytest.raises(UnsafePickleError):
        check_sam_mask_file(tmp_path / "evil.npz")
    assert not marker.exists()


def test_check_sam_mask_file_unreadable(tmp_path: Path) -> None:
    from chasm.data.swpc import check_sam_mask_file

    (tmp_path / "junk.npz").write_bytes(b"not a zip")
    with pytest.raises(DataError, match="Cannot open"):
        check_sam_mask_file(tmp_path / "junk.npz")
