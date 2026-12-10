"""Run-length encoding of boolean masks, in the COCO uncompressed-RLE layout.

A mask of shape (H, W) is encoded as `{"size": [H, W], "counts": [c0, c1, ...]}`:

* the pixels are read column-major (Fortran order: down each column, columns left to right),
  exactly like pycocotools;
* `counts` alternate run lengths, starting with a run of False (so `c0` is 0 if the first pixel
  is True);
* the counts sum to H * W.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

from chasm.data.errors import DataError

RLE = dict[str, Any]


def encode(mask: npt.ArrayLike) -> RLE:
    """Encode a 2-D bool mask."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise DataError(f"Mask must be 2-D, got shape {arr.shape}")
    h, w = arr.shape
    flat = arr.ravel(order="F")
    if flat.size == 0:
        return {"size": [h, w], "counts": [0]}
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], change, [flat.size]))
    counts = np.diff(bounds).tolist()
    if flat[0]:
        counts.insert(0, 0)
    return {"size": [h, w], "counts": counts}


def decode(rle: RLE) -> npt.NDArray[np.bool_]:
    """Inverse of `encode`. Raises `DataError` if the counts don't match the size."""
    try:
        h, w = (int(v) for v in rle["size"])
        counts = np.asarray(rle["counts"], dtype=np.int64)
    except (KeyError, TypeError, ValueError) as exc:
        raise DataError(f"Malformed RLE: {exc}") from exc
    if h < 0 or w < 0 or counts.ndim != 1 or (counts < 0).any() or int(counts.sum()) != h * w:
        raise DataError("Malformed RLE: counts do not sum to height * width")
    values = np.arange(counts.size) % 2 == 1
    flat = np.repeat(values, counts)
    return flat.reshape((h, w), order="F")
