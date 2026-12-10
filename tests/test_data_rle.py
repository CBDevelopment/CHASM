import time

import numpy as np
import pytest

from chasm.data.errors import DataError
from chasm.data.rle import decode, encode


def test_known_column_major_layout() -> None:
    mask = np.array([[1, 0, 0], [1, 1, 0]], dtype=bool)
    # column-major: col0 = 1,1; col1 = 0,1; col2 = 0,0  -> 1 1 0 1 0 0
    assert encode(mask) == {"size": [2, 3], "counts": [0, 2, 1, 1, 2]}


def test_all_false_and_all_true() -> None:
    assert encode(np.zeros((2, 2), bool)) == {"size": [2, 2], "counts": [4]}
    assert encode(np.ones((2, 2), bool)) == {"size": [2, 2], "counts": [0, 4]}


def test_empty_mask() -> None:
    rle = encode(np.zeros((0, 5), bool))
    assert decode(rle).shape == (0, 5)


@pytest.mark.parametrize("seed", range(5))
def test_random_roundtrip(seed: int) -> None:
    rng = np.random.default_rng(seed)
    mask = rng.random((37, 53)) > 0.6
    assert np.array_equal(decode(encode(mask)), mask)


def test_blob_roundtrip_non_square() -> None:
    mask = np.zeros((40, 60), bool)
    mask[5:20, 10:50] = True
    out = decode(encode(mask))
    assert out.shape == (40, 60) and np.array_equal(out, mask)


def test_encode_rejects_non_2d() -> None:
    with pytest.raises(DataError):
        encode(np.zeros((2, 2, 2), bool))


@pytest.mark.parametrize(
    "bad",
    [
        {"size": [2, 2], "counts": [1, 1]},
        {"size": [2, 2], "counts": [-1, 5]},
        {"counts": [4]},
        {"size": "x", "counts": [4]},
    ],
)
def test_decode_rejects_malformed(bad: dict) -> None:  # type: ignore[type-arg]
    with pytest.raises(DataError):
        decode(bad)


def test_full_size_encode_is_fast() -> None:
    mask = np.zeros((2550, 3300), bool)
    mask[300:2000, 500:2500] = True
    start = time.perf_counter()
    rle = encode(mask)
    assert time.perf_counter() - start < 1.0
    assert np.array_equal(decode(rle), mask)
