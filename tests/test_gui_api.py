"""HTTP API against a synthetic dataset (docs/gui-api-contract.md; matrix IDs in docstrings)."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chasm.data.npz import load_npz, save_npz
from chasm.data.swpc import Drawing, ToolSelectionStore
from chasm.gui.app import create_app
from chasm.gui.config import AreaFilter, GuiConfig
from tests.gui_dataset import (
    DRAWINGS,
    FIXTURE_MAX_AREA,
    FIXTURE_MIN_AREA,
    KEPT_MASKS,
    Dataset,
    make_dataset,
    mask_array,
    mask_dict,
)


def _zero_d(obj: Any) -> Any:
    arr = np.empty((), dtype=object)
    arr[()] = obj
    return arr


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


def make_client(ds: Dataset, **kw: Any) -> TestClient:
    options: dict[str, Any] = {
        "area": AreaFilter(FIXTURE_MIN_AREA, FIXTURE_MAX_AREA),
        "static_dir": None,
        **kw,
    }
    config = GuiConfig(
        drawings=ds.drawings, sam_masks=ds.sam_masks, save_dir=ds.save_dir, **options
    )
    return TestClient(create_app(config), base_url="http://127.0.0.1")


@pytest.fixture
def client(ds: Dataset) -> Iterator[TestClient]:
    with make_client(ds) as c:
        yield c


def first(client: TestClient) -> dict[str, Any]:
    r = client.post("/api/session/next", json={"from": None})
    assert r.status_code == 200, r.text
    drawing: dict[str, Any] = r.json()["drawing"]
    return drawing


def save_body(*mask_ids: str, **kw: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "annotations": [
            {"mask_id": m, "confidence": "3", "id": str(10 + i), "polarity": "+", "flagged": False}
            for i, m in enumerate(mask_ids)
        ],
        "true_chs": len(mask_ids),
        "no_ch": False,
        "quality": "Good",
        "elapsed_seconds": 5.0,
    }
    body.update(kw)
    return body


# ---------------------------------------------------------------------------- session


def test_session_info(client: TestClient) -> None:
    r = client.get("/api/session")
    assert r.status_code == 200
    assert r.json() == {
        "total": 3,
        "done": 1,
        "config": {"min_area": FIXTURE_MIN_AREA, "max_area": FIXTURE_MAX_AREA},
        "current": None,
    }


def test_drawing_payload_shape(client: TestClient) -> None:
    """DAT-17, RND-04: display-scale polygons, ids, scale; DAT-12 listing order (year, name)."""
    d = first(client)
    assert d["index"] == 0 and d["name"] == DRAWINGS[0][0]
    assert (d["year"], d["date"], d["time"]) == ("2017", "2017-01-01", "03:30")
    assert (d["width"], d["height"]) == (200, 150)
    assert (d["display_width"], d["display_height"], d["scale"]) == (200, 150, 1.0)
    assert d["image_url"] == "/api/drawings/0/image"
    assert [m["id"] for m in d["masks"]] == ["m0", "m1", "m2", "m3"]  # filtered, in file order
    assert len(d["masks"]) == KEPT_MASKS
    m0 = d["masks"][0]
    assert m0["area"] == 2000 and not m0["derived"] and m0["bbox"] == [10, 10, 50, 40]
    assert m0["predicted_iou"] == pytest.approx(0.9)
    assert d["existing"] is None and d["warnings"] == []


def test_no_bitmap_in_payload(client: TestClient) -> None:
    """DAT-17: full-resolution masks never reach the browser."""
    d = first(client)
    text = json.dumps(d)
    assert "segmentation" not in text
    assert len(text) < 20_000


def test_hole_filled_in_polygons(client: TestClient) -> None:
    """SEL-13: arr_3 has a hole but only its outer ring is sent."""
    d = first(client)
    assert len(d["masks"][3]["polygons"]) == 1


def test_first_next_loads_first_undone(client: TestClient) -> None:
    """NAV-01: the first drawing."""
    assert first(client)["index"] == 0


def test_next_skips_done(client: TestClient) -> None:
    """NAV-04: drawing 1 already has an annotation, so Next from 0 goes to 2."""
    first(client)
    r = client.post("/api/session/next", json={"from": 0})
    assert r.json()["drawing"]["index"] == 2


def test_next_past_end_returns_finished(client: TestClient) -> None:
    """NAV-06."""
    r = client.post("/api/session/next", json={"from": 2})
    assert r.status_code == 200 and r.json() == {"finished": True}


def test_legacy_name_counts_as_done(ds: Dataset) -> None:
    """NAV-04, SAV-11."""
    save_npz(
        ds.save_dir / "boul_neutl_fd_20170101_.npz",
        info=np.empty(0, dtype=object),
        **{"SAM Detected": np.array("0"), "True CHs": np.array("0")},
    )
    with make_client(ds) as c:
        assert c.get("/api/session").json()["done"] == 2
        assert c.post("/api/session/next", json={"from": None}).json()["drawing"]["index"] == 2


def test_previous_clamps_at_first(client: TestClient) -> None:
    """NAV-07."""
    r = client.post("/api/session/previous", json={"from": 0})
    assert r.json()["drawing"]["index"] == 0
    r = client.post("/api/session/previous", json={"from": 2})
    assert r.json()["drawing"]["index"] == 1  # does not skip done drawings (NAV-08)


def test_previous_loads_existing_annotation(client: TestClient) -> None:
    """NAV-07, ANN-10: the saved annotation comes back, matched to its SAM mask."""
    d = client.post("/api/session/previous", json={"from": 2}).json()["drawing"]
    ex = d["existing"]
    assert ex["true_chs"] == 1 and ex["quality"] == "Good" and ex["elapsed_seconds"] == 12.5
    (a,) = ex["annotations"]
    assert a["mask"]["id"] == "m0" and a["id"] == "87" and a["confidence"] == "3"
    assert (a["polarity"], a["flagged"]) == ("-", False)


def test_get_drawing_by_index(client: TestClient) -> None:
    r = client.get("/api/drawings/2")
    assert r.json()["drawing"]["name"] == DRAWINGS[2][0]


def test_unknown_drawing_index_404(client: TestClient) -> None:
    for path in ("/api/drawings/3", "/api/drawings/-1", "/api/drawings/3/image"):
        r = client.get(path)
        assert r.status_code == 404, path
        assert r.json()["error"]["code"] == "unknown_drawing"
    assert client.get("/api/drawings/abc").status_code == 422


def test_path_traversal_impossible(client: TestClient) -> None:
    """Routes take integer indices only; file names never come from the client."""
    for path in ("/api/drawings/..%2f..%2fetc%2fpasswd", "/api/drawings/../../x", "/api/%2e%2e/x"):
        assert client.get(path).status_code in (404, 422)
    assert client.post("/api/session/next", json={"from": "../x"}).status_code == 422


def test_image_is_display_jpeg(client: TestClient) -> None:
    r = client.get("/api/drawings/0/image")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.content[:2] == b"\xff\xd8"


# -------------------------------------------------------------------- merge / subtract


def test_merge_and_subtract(client: TestClient, ds: Dataset) -> None:
    """MRG-04..06, DAT-18."""
    first(client)
    r = client.post("/api/drawings/0/merge", json={"ids": ["m0", "m1"]})
    assert r.status_code == 200
    m = r.json()["mask"]
    assert m["id"] == "d1" and m["derived"] is True and m["area"] == 2000 + 2000 - 400
    assert m["predicted_iou"] is None
    r = client.post("/api/drawings/0/subtract", json={"ids": ["m2", "m3"]})
    assert r.json()["mask"]["id"] == "d2" and r.json()["mask"]["area"] == 2000
    # the operands are consumed: they no longer appear when the drawing is reloaded
    ids = [x["id"] for x in client.get("/api/drawings/0").json()["drawing"]["masks"]]
    assert ids == ["d1", "d2"]


def test_merge_errors_422(client: TestClient) -> None:
    """MRG-08, MRG-02: wording kept, duplicates rejected."""
    first(client)
    r = client.post("/api/drawings/0/merge", json={"ids": ["m0"]})
    assert r.status_code == 422 and "at least two" in r.json()["error"]["message"]
    r = client.post("/api/drawings/0/merge", json={"ids": ["m0", "m0"]})
    assert r.status_code == 422 and r.json()["error"]["code"] == "duplicate_ids"
    r = client.post("/api/drawings/0/subtract", json={"ids": ["m0", "m1", "m2"]})
    assert r.status_code == 422 and "only subtract two" in r.json()["error"]["message"]


def test_consumed_operands_cannot_be_reused(client: TestClient) -> None:
    """MRG-06, MRG-11."""
    first(client)
    merged = client.post("/api/drawings/0/merge", json={"ids": ["m0", "m1"]}).json()["mask"]["id"]
    r = client.post("/api/drawings/0/subtract", json={"ids": [merged, "m0"]})
    assert r.status_code == 404


def test_subtract_empty_result_rejected(ds: Dataset) -> None:
    """MRG-09: a minus b is empty when a lies inside b (and the reverse order works)."""
    outer = mask_dict(2)
    inner = mask_dict(2)
    seg = np.zeros_like(outer["segmentation"])
    seg[90:110, 110:130] = True
    inner.update(segmentation=seg, area=int(seg.sum()))
    path = next((ds.sam_masks / "2017").glob("2017-01-01*"))
    members = {"arr_0": _zero_d(outer), "arr_1": _zero_d(inner)}
    save_npz(path, **members)
    with make_client(ds) as c:
        c.post("/api/session/next", json={"from": None})
        r = c.post("/api/drawings/0/subtract", json={"ids": ["m1", "m0"]})
        assert r.status_code == 422 and r.json()["error"]["code"] == "empty_result"
        r = c.post("/api/drawings/0/subtract", json={"ids": ["m0", "m1"]})
        assert r.status_code == 200 and r.json()["mask"]["area"] == 2000 - 400


def test_merge_unknown_id_404(client: TestClient) -> None:
    """MRG-11, ERR-06."""
    first(client)
    r = client.post("/api/drawings/0/merge", json={"ids": ["m0", "m99"]})
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown_mask"
    r = client.post("/api/drawings/0/merge", json={"ids": ["m4", "m0"]})  # filtered out
    assert r.status_code == 404


# ------------------------------------------------------------------------------- save


def test_save_writes_npz_and_json(client: TestClient, ds: Dataset) -> None:
    """SAV-01..07, SAV-12: published schema, JSON copy, readable by the data layer."""
    first(client)
    r = client.post("/api/drawings/0/save", json=save_body("m0", "m3", true_chs=3, quality="Bad"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["saved"] is True and body["warnings"] == []
    npz = Path(body["npz"])
    assert npz == ds.save_dir / "2017" / "DATA-boul_neutl_fd_20170101_0330.npz"
    assert Path(body["json"]).is_file()
    data = load_npz(npz)
    assert set(data) == {"info", "SAM Detected", "True CHs", "All Detected", "Quality"}
    assert (int(data["SAM Detected"]), int(data["True CHs"])) == (2, 3)
    assert not bool(data["All Detected"]) and str(data["Quality"]) == "Bad"
    np.testing.assert_array_equal(data["info"][1]["mask_region"]["segmentation"], mask_array(3))
    assert data["info"][0]["mask_region"]["bbox"] == [10, 10, 50, 40]  # SAM metadata kept
    sel = ToolSelectionStore(ds.save_dir).load(
        Drawing.from_path(ds.drawings / "2017" / DRAWINGS[0][0])
    )
    assert sel is not None and [a.id for a in sel.info] == ["10", "11"]
    # now done: Next from the start skips it
    assert client.post("/api/session/next", json={"from": None}).json()["drawing"]["index"] == 2


def test_merged_mask_saved_with_only_segmentation_and_area(client: TestClient) -> None:
    """ANN-04, MRG-06."""
    first(client)
    mid = client.post("/api/drawings/0/merge", json={"ids": ["m0", "m1"]}).json()["mask"]["id"]
    r = client.post("/api/drawings/0/save", json=save_body(mid))
    region = load_npz(Path(r.json()["npz"]))["info"][0]["mask_region"]
    assert set(region) == {"segmentation", "area"} and region["area"] == 3600


def test_elapsed_seconds_accumulates(client: TestClient) -> None:
    """NAV-10."""
    first(client)
    r1 = client.post("/api/drawings/0/save", json=save_body("m0", elapsed_seconds=10))
    r2 = client.post("/api/drawings/0/save", json=save_body("m0", "m1", elapsed_seconds=2.5))
    assert json.loads(Path(r2.json()["json"]).read_text())["elapsed_seconds"] == 12.5
    assert r1.json()["json"] == r2.json()["json"]
    d = client.get("/api/drawings/0").json()["drawing"]
    assert d["existing"]["elapsed_seconds"] == 12.5 and len(d["existing"]["annotations"]) == 2


def test_no_ch_saves_empty(client: TestClient) -> None:
    """SCR-10: 'No Coronal Holes' with zero annotations."""
    first(client)
    r = client.post("/api/drawings/0/save", json=save_body(true_chs=0, no_ch=True))
    assert r.status_code == 200
    data = load_npz(Path(r.json()["npz"]))
    assert len(data["info"]) == 0 and bool(data["All Detected"])


def test_no_ch_with_annotations_422(client: TestClient) -> None:
    """Decision 5."""
    first(client)
    r = client.post("/api/drawings/0/save", json=save_body("m0", no_ch=True))
    assert r.status_code == 422 and r.json()["error"]["code"] == "no_ch_with_annotations"


def test_nothing_to_save_422(client: TestClient) -> None:
    """SAV-02, SAV-03: no annotation and the box unchecked is not a save."""
    first(client)
    r = client.post("/api/drawings/0/save", json=save_body(true_chs=0))
    assert r.status_code == 422 and r.json()["error"]["code"] == "nothing_to_save"


def test_invalid_values_422(client: TestClient) -> None:
    """ERR-07."""
    first(client)
    for patch in (
        {"confidence": "9"},
        {"polarity": "*"},
        {"flagged": "maybe"},
    ):
        body = save_body("m0")
        body["annotations"][0].update(patch)
        r = client.post("/api/drawings/0/save", json=body)
        assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request", patch
    assert client.post("/api/drawings/0/save", json=save_body("m0", true_chs=-1)).status_code == 422
    body = save_body("m0")
    body["quality"] = "Meh"
    assert client.post("/api/drawings/0/save", json=body).status_code == 422
    assert client.post("/api/drawings/0/save", json={"annotations": []}).status_code == 422


def test_unknown_mask_404(client: TestClient) -> None:
    """ERR-06."""
    first(client)
    r = client.post("/api/drawings/0/save", json=save_body("m77"))
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown_mask"


def test_warnings_duplicate_empty_repeated_id(client: TestClient) -> None:
    """Decision 6: all three are warnings, and the file is still written."""
    first(client)
    body = save_body("m0", "m0", "m1")
    body["annotations"][0]["id"] = ""
    body["annotations"][1]["id"] = "5"
    body["annotations"][2]["id"] = "5"
    r = client.post("/api/drawings/0/save", json=body)
    assert r.status_code == 200
    text = " | ".join(r.json()["warnings"])
    assert "more than once" in text and "empty id" in text and "'5' is used more than once" in text
    assert Path(r.json()["npz"]).is_file()


def test_save_failure_500_message(
    client: TestClient, ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SAV-20: a write error is reported, not swallowed."""
    first(client)

    def boom(*a: object, **k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("chasm.data.swpc.save_npz", boom)
    r = client.post("/api/drawings/0/save", json=save_body("m0"))
    assert r.status_code == 500 and "disk full" in r.json()["error"]["message"]
    assert not list(ds.save_dir.rglob("*0330*"))


# ------------------------------------------------------------------------------ errors


def test_error_shape_for_unknown_route(client: TestClient) -> None:
    r = client.get("/api/nope")
    assert r.status_code == 404 and set(r.json()) == {"error"}


def test_placeholder_page_without_static_bundle(client: TestClient) -> None:
    """ERR-09: a friendly page, not a stack trace."""
    r = client.get("/")
    assert r.status_code == 200 and "not built" in r.text


def test_static_bundle_served_when_present(ds: Dataset, tmp_path: Path) -> None:
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<h1>app</h1>")
    config = GuiConfig(ds.drawings, ds.sam_masks, ds.save_dir, static_dir=static)
    with TestClient(create_app(config), base_url="http://127.0.0.1") as c:
        assert c.get("/").text == "<h1>app</h1>"
        assert c.get("/api/session").status_code == 200  # the API still wins


def test_foreign_host_header_refused(client: TestClient) -> None:
    """DNS rebinding: a page on another site cannot talk to this local app."""
    r = client.get("/api/session", headers={"host": "evil.example:8765"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "bad_host"
    assert client.get("/api/session", headers={"host": "localhost:8765"}).status_code == 200
    assert client.get("/api/session", headers={"host": "[::1]:8765"}).status_code == 200


# ----------------------------------------------------------------- per-drawing problems


def test_corrupt_image_error(ds: Dataset) -> None:
    """ERR-01: a clear error that names the index so the browser can continue."""
    (ds.drawings / "2017" / DRAWINGS[0][0]).write_bytes(b"garbage")
    with make_client(ds) as c:
        r = c.post("/api/session/next", json={"from": None})
        assert r.status_code == 422
        err = r.json()["error"]
        assert err["code"] == "bad_image" and err["index"] == 0
        assert (
            c.post("/api/session/next", json={"from": err["index"]}).json()["drawing"]["index"] == 2
        )


def test_no_match_error_message(ds: Dataset) -> None:
    """DAT-13: missing mask file -> error naming the drawing; Next continues."""
    for p in (ds.sam_masks / "2017").glob("2017-01-01*"):
        p.unlink()
    with make_client(ds) as c:
        r = c.post("/api/session/next", json={"from": None})
        err = r.json()["error"]
        assert r.status_code == 422 and err["code"] == "no_mask_file" and err["index"] == 0
        assert DRAWINGS[0][0] in err["message"]
        assert c.post("/api/session/next", json={"from": 0}).json()["drawing"]["index"] == 2


def test_shape_mismatch_error(ds: Dataset) -> None:
    """DAT-07."""
    from PIL import Image

    Image.new("RGB", (100, 80)).save(ds.drawings / "2017" / DRAWINGS[0][0])
    with make_client(ds) as c:
        r = c.get("/api/drawings/0")
        assert r.status_code == 422 and r.json()["error"]["code"] == "shape_mismatch"
        assert "100x80" in r.json()["error"]["message"]


def test_second_matching_mask_file_warns(ds: Dataset) -> None:
    """DAT-12: two files for one date, neither with the drawing's time."""
    src = next((ds.sam_masks / "2017").glob("2017-01-01*"))
    (ds.sam_masks / "2017" / "2017-01-01T09-00_SAMMask.npz").write_bytes(src.read_bytes())
    src.rename(ds.sam_masks / "2017" / "2017-01-01T05-00_SAMMask.npz")
    with make_client(ds) as c:
        d = c.get("/api/drawings/0").json()["drawing"]
        assert len(d["warnings"]) == 1 and "T05-00" in d["warnings"][0]


def test_only_filtered_masks_kept_and_area_override(ds: Dataset) -> None:
    """DAT-16, DAT-05: only masks inside the filter reach the browser; flags override it."""
    with make_client(ds, area=AreaFilter(1, 10**9)) as c:
        d = c.get("/api/drawings/0").json()["drawing"]
        assert len(d["masks"]) == 6
