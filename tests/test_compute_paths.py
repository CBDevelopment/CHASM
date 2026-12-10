import pytest

from chasm.compute import ComputeError
from chasm.compute.paths import check_key, clean_prefix


@pytest.mark.parametrize("key", ["a", "data/drawings/2017/a.png", "wheels/ab12/x.whl"])
def test_check_key_accepts_relative_keys(key: str) -> None:
    assert check_key(key) == key


@pytest.mark.parametrize(
    "key", ["", "/a", "a/", "../a", "a/../b", "a//b", "a/./b", "a\\b", "..", "."]
)
def test_check_key_rejects_unsafe_keys(key: str) -> None:
    with pytest.raises(ComputeError, match="unsafe volume path"):
        check_key(key)


@pytest.mark.parametrize(
    ("given", "clean"), [("data/", "data"), ("data", "data"), (" a/b// ", "a/b"), ("", "")]
)
def test_clean_prefix(given: str, clean: str) -> None:
    assert clean_prefix(given) == clean


@pytest.mark.parametrize("bad", ["/", "/abs", "../x", "a/../b", "a//b"])
def test_clean_prefix_rejects_unsafe(bad: str) -> None:
    with pytest.raises(ComputeError, match="unsafe volume path"):
        clean_prefix(bad)
