"""SDO map preparation for the CHASM-SWPC model: resolution pyramid and input normalization.

numpy only (no typer, rich, torch, astropy), so the lean pod entry can import it.

Axis convention: every function that reduces resolution takes the two spatial axes explicitly.
The default `(0, 1)` is `(H, W)` or `(H, W, C)`; use `axes=(1, 2)` for `(C, H, W)`.

The model expects the old CHRONNOS normalization, applied when data is loaded: per channel
`ImageNormalize(vmin, vmax, stretch, clip=True)` (astropy), then `x * 2 - 1`:

* AIA channels: `x = clip(x / vmax, 0, 1)`, then `AsinhStretch(a=0.005)`:
  `y = arcsinh(x / a) / arcsinh(1 / a)`.
* HMI 6173: `x = clip((x + 100) / 200, 0, 1)`, linear.

The constants are those of `chronnos/data/convert.py` (`sdo_norms`). Missing values (NaN) are
set to 0 before normalizing, as the old code did with `np.nan_to_num`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from chasm.data.sdo import WAVELENGTHS

Array = npt.NDArray[Any]

ASINH_A = 0.005
OUT_SIZE = 512  # the preprocessed frame, pixels a side
PADDING_FACTOR = 0.1  # solar radii between the limb and the frame edge (old `prepMap`)
DISK_RADIUS_PX = OUT_SIZE / (2 * (1 + PADDING_FACTOR))  # 232.73: the limb in a 512 px frame
MASK_THRESHOLD = 0.1  # the old MaskDataset: block-mean >= 0.1 is a positive pixel


@dataclass(frozen=True)
class Norm:
    """One channel's stretch: `[vmin, vmax]` mapped to `[0, 1]`, linear or asinh."""

    vmin: float
    vmax: float
    asinh: bool


SDO_NORMS: dict[int, Norm] = {
    94: Norm(0.0, 445.5, True),
    131: Norm(0.0, 981.3, True),
    171: Norm(0.0, 6457.5, True),
    193: Norm(0.0, 7757.31, True),
    211: Norm(0.0, 6539.8, True),
    304: Norm(0.0, 3756.0, True),
    335: Norm(0.0, 915.0, True),
    6173: Norm(-100.0, 100.0, False),
}


def reduce_resolution(
    arr: Array, res: int, axes: tuple[int, int] = (0, 1)
) -> npt.NDArray[np.float32]:
    """Block-mean `arr` down to `res` x `res` along the two spatial `axes`.

    `res` must divide both spatial sizes (512 -> 8, 16, ..., 256); anything else raises
    `ValueError`. Other axes (channels) are kept. Returns float32; a mask gives fractional values.
    NaN propagates (clean the data first). `res` equal to the size returns a float32 copy.
    """
    if res < 1:
        raise ValueError(f"res must be positive, got {res}")
    a0, a1 = (ax % arr.ndim for ax in axes)
    if a0 == a1 or arr.ndim < 2:
        raise ValueError(f"axes {axes} must be two different axes of a {arr.ndim}-D array")
    h, w = arr.shape[a0], arr.shape[a1]
    if h % res or w % res:
        raise ValueError(
            f"cannot reduce a {h}x{w} map to {res}x{res}: {res} must divide both sizes"
        )
    if res == h == w:
        return np.array(arr, dtype=np.float32)
    shape: list[int] = []
    mean_axes: list[int] = []
    for i, n in enumerate(arr.shape):
        if i in (a0, a1):
            shape += [res, n // res]
            mean_axes.append(len(shape) - 1)
        else:
            shape.append(n)
    reduced = np.asarray(arr, dtype=np.float32).reshape(shape).mean(axis=tuple(mean_axes))
    return np.asarray(reduced, dtype=np.float32)


def normalize_channel(arr: Array, wavelength: int) -> npt.NDArray[np.float32]:
    """One map clipped and stretched to `[0, 1]` (float32). NaN becomes 0 before clipping."""
    try:
        norm = SDO_NORMS[wavelength]
    except KeyError:
        raise ValueError(
            f"unknown wavelength {wavelength}; choose from {list(SDO_NORMS)}"
        ) from None
    data = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0)
    x = np.clip((data - norm.vmin) / (norm.vmax - norm.vmin), 0.0, 1.0)
    if norm.asinh:
        x = np.arcsinh(x / ASINH_A) / np.arcsinh(1.0 / ASINH_A)
    return x.astype(np.float32)


def to_model_input(channels: Mapping[int, Array] | Sequence[Array]) -> npt.NDArray[np.float32]:
    """Eight maps -> the network input `(8, H, W)` float32 in `[-1, 1]` (`normalized * 2 - 1`).

    `channels` is a mapping wavelength -> map, or a sequence already in `WAVELENGTHS` order.
    """
    if isinstance(channels, Mapping):
        missing = [w for w in WAVELENGTHS if w not in channels]
        if missing:
            raise ValueError(f"missing wavelengths {missing}")
        maps = [channels[w] for w in WAVELENGTHS]
    else:
        maps = list(channels)
        if len(maps) != len(WAVELENGTHS):
            raise ValueError(f"expected {len(WAVELENGTHS)} maps, got {len(maps)}")
    shapes = {np.shape(m) for m in maps}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError(f"all maps must be 2-D and the same shape, got {sorted(shapes)}")
    cube = np.stack([normalize_channel(m, w) for m, w in zip(maps, WAVELENGTHS, strict=True)])
    return np.asarray(cube * 2.0 - 1.0, dtype=np.float32)


def training_mask(mask: Array, res: int) -> npt.NDArray[np.float32]:
    """The target at `res`: block-mean of the binary mask, then `>= 0.1` as 0/1 float32.

    Accepts `(H, W)` or the published `(H, W, 1)`; returns `(res, res)`.
    """
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"expected an (H, W) or (H, W, 1) mask, got shape {arr.shape}")
    reduced = reduce_resolution(arr != 0, res)
    return (reduced >= MASK_THRESHOLD).astype(np.float32)
