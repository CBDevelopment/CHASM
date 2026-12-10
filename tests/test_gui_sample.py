"""Optional check against the real Zenodo data (DAT-22). Set CHASM_SAMPLE_DIR=data to run.

The folder must hold `drawings/`, `sam_masks/` and `tool_selections/`. Nothing is written into it:
saves go to a temporary folder.
"""

import json
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from chasm.gui.app import create_app
from chasm.gui.config import GuiConfig

SAMPLE = os.environ.get("CHASM_SAMPLE_DIR")
pytestmark = pytest.mark.skipif(not SAMPLE, reason="CHASM_SAMPLE_DIR is not set")


def test_real_masks_load_filter_polygons(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert SAMPLE is not None
    root = Path(SAMPLE)
    config = GuiConfig(
        drawings=root / "drawings",
        sam_masks=root / "sam_masks",
        save_dir=tmp_path / "out",  # never write into the real data
        static_dir=None,
    )
    with TestClient(create_app(config), base_url="http://127.0.0.1") as c:
        info = c.get("/api/session").json()
        assert info["total"] > 1000
        t0 = time.perf_counter()
        r = c.get("/api/drawings/0")
        cold = time.perf_counter() - t0
        assert r.status_code == 200, r.text
        d = r.json()["drawing"]
        assert d["date"].startswith("2017") and len(d["masks"]) > 0
        assert max(d["display_width"], d["display_height"]) <= 1600
        for m in d["masks"]:
            assert 5000 <= m["area"] <= 1_000_000 and m["polygons"]
        size_kb = len(r.content) / 1024
        t1 = time.perf_counter()
        img = c.get(d["image_url"])
        image_s = time.perf_counter() - t1
        assert img.status_code == 200 and img.content[:2] == b"\xff\xd8"
        t2 = time.perf_counter()
        again = c.get("/api/drawings/0")
        warm = time.perf_counter() - t2
        assert again.json() == r.json()
        a, b = d["masks"][0]["id"], d["masks"][1]["id"]
        t3 = time.perf_counter()
        merged = c.post("/api/drawings/0/merge", json={"ids": [a, b]})
        merge_s = time.perf_counter() - t3
        assert merged.status_code == 200
        saved = c.post(
            "/api/drawings/0/save",
            json={
                "annotations": [
                    {"mask_id": merged.json()["mask"]["id"], "confidence": "3", "id": "1",
                     "polarity": "+", "flagged": False}
                ],
                "true_chs": 1,
                "no_ch": False,
                "quality": "Good",
                "elapsed_seconds": 1.0,
            },
        )  # fmt: skip
        assert saved.status_code == 200 and str(tmp_path) in saved.json()["npz"]
        doc = json.loads(Path(saved.json()["json"]).read_text())
        assert doc["info"][0]["mask_region"]["segmentation"]["size"] == [d["height"], d["width"]]
    with capsys.disabled():
        print(
            f"\n[real data] {d['name']}: {d['width']}x{d['height']}, {len(d['masks'])} masks, "
            f"payload {size_kb:.0f} KB, cold GET {cold:.2f}s, warm {warm:.3f}s, "
            f"image {image_s:.2f}s, merge {merge_s:.2f}s"
        )
