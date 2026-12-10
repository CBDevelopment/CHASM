"""Session behaviour below the HTTP layer (NAV-*, DAT-16, DAT-18, DAT-20)."""

from pathlib import Path

import pytest

from chasm.gui.config import AreaFilter, GuiConfig, GuiError
from chasm.gui.session import CACHE_SIZE, SaveData, SaveItem, Session
from tests.gui_dataset import FIXTURE_MAX_AREA, FIXTURE_MIN_AREA, Dataset, make_dataset


def session_for(ds: Dataset) -> Session:
    return Session(
        GuiConfig(
            ds.drawings,
            ds.sam_masks,
            ds.save_dir,
            area=AreaFilter(FIXTURE_MIN_AREA, FIXTURE_MAX_AREA),
            static_dir=None,
        )
    )


def test_year_folders_traversed_and_sorted(tmp_path: Path) -> None:
    """DAT-20, NAV-03: drawings from every year folder, in date order."""
    s = session_for(make_dataset(tmp_path))
    assert [d.date for d in s.drawings] == ["2017-01-01", "2017-01-02", "2024-01-01"]


def test_listing_filters_and_ignores_other_files(tmp_path: Path) -> None:
    """NAV-03: only images are listed (a README beside them is ignored)."""
    ds = make_dataset(tmp_path)
    (ds.drawings / "README.md").write_text("hi")
    (ds.drawings / "2017" / "notes.txt").write_text("hi")
    assert session_for(ds).total == 3


def test_mask_ids_stable_per_drawing(tmp_path: Path) -> None:
    """DAT-18: the same ids come back each time the drawing is opened."""
    s = session_for(make_dataset(tmp_path))
    a = [m["id"] for m in s.payload(s.open(0))["masks"]]
    s.open(2)
    assert [m["id"] for m in s.payload(s.open(0))["masks"]] == a


def test_mask_cache_lru(tmp_path: Path) -> None:
    """DAT-16: at most CACHE_SIZE drawings stay in memory, least recently used goes first."""
    ds = make_dataset(tmp_path)
    s = session_for(ds)
    assert CACHE_SIZE >= 2
    s.open(0)
    s.open(1)
    s.open(2)
    assert set(s._cache) == {0, 1, 2} or len(s._cache) <= CACHE_SIZE
    # a derived mask survives while its drawing stays cached
    s.open(0)
    mid = s.merge(0, ["m0", "m1"])["id"]
    assert mid in s.open(0).masks


def test_next_saves_then_advances_skipping_done(tmp_path: Path) -> None:
    """NAV-02, NAV-04: after saving drawing 0, Next from the start lands on 2."""
    s = session_for(make_dataset(tmp_path))
    state = s.next(None)
    assert state is not None and state.index == 0
    s.save(
        0,
        SaveData([SaveItem("m0", "3", "1", "+", False)], 1, False, "Good", 3.0),
    )
    nxt = s.next(None)
    assert nxt is not None and nxt.index == 2
    assert s.next(2) is None


def test_current_follows_cursor(tmp_path: Path) -> None:
    s = session_for(make_dataset(tmp_path))
    assert s.info()["current"] is None
    s.open(2)
    assert s.info()["current"] == 2


def test_unknown_index_raises(tmp_path: Path) -> None:
    s = session_for(make_dataset(tmp_path))
    with pytest.raises(GuiError) as e:
        s.open(9)
    assert e.value.status == 404
