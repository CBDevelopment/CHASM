"""The torch training dataset: day cubes and labels at one stage resolution.

Port of the old `CombinedCHDataset` (`x * 2 - 1` inputs, labels `>= 0.1` after a block mean,
random vertical and horizontal flips with probability `flip_prob` each). The cube is normalized at
512 px and then block-reduced, as the old pipeline did (`convertMaps`); the label is the flipped
published mask (see `chasm.data.sdo`) block-reduced and thresholded. Flips come from an injected
`numpy.random.Generator`, so a seeded run is repeatable. With DataLoader workers each worker should
get its own generator (`worker_init_fn`, see `chasm.train.trainer`).

Python 3.12 syntax only (a pod may import this).
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor
from torch.utils.data import Dataset

from chasm.prep.sdo import reduce_resolution, training_mask
from chasm.train.days import SIZE, DayStore


def reduced_cube(cube: npt.NDArray[np.float16], res: int) -> npt.NDArray[np.float32]:
    """The `(C, 512, 512)` cube block-averaged to `(C, res, res)` float32."""
    return reduce_resolution(cube, res, axes=(1, 2))


class CHDataset(Dataset[tuple[Tensor, Tensor]]):
    """`(x, y)` pairs: `x` `(8, res, res)` float32 in [-1, 1], `y` `(1, res, res)` float32 0/1."""

    def __init__(
        self,
        store: DayStore,
        days: Sequence[str],
        resolution: int,
        *,
        flip_prob: float = 0.5,
        rng: np.random.Generator | None = None,
        augment: bool = True,
    ) -> None:
        if not days:
            raise ValueError("a dataset needs at least one day")
        if SIZE % resolution:
            raise ValueError(f"resolution {resolution} does not divide {SIZE}")
        self.store = store
        self.days = list(days)
        self.resolution = resolution
        self.flip_prob = flip_prob
        self.augment = augment
        self.rng = rng if rng is not None else np.random.default_rng()
        self._x: list[npt.NDArray[np.floating]] | None = None
        self._y: list[npt.NDArray[np.uint8]] | None = None
        if store.cache:
            self._materialize()

    def _item(self, date: str) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.uint8]]:
        cube = self.store.cube(date)
        x: npt.NDArray[np.floating] = (
            cube if self.resolution == SIZE else reduced_cube(cube, self.resolution)
        )
        if self.resolution <= 128:
            x = np.asarray(x, dtype=np.float32)
        y = training_mask(self.store.label(date), self.resolution).astype(np.uint8)
        return x, y

    def _materialize(self) -> None:
        """Keep the reduced arrays of every day (float16 above 128 px, to save memory)."""
        items = [self._item(d) for d in self.days]
        self._x = [x for x, _ in items]
        self._y = [y for _, y in items]

    def __len__(self) -> int:
        return len(self.days)

    def positive_weight(self) -> float:
        """`sum(y) / sum(1 - y)` over all days at this resolution: the old loss weight `norm`.

        Counts the labels as stored (before flips, which do not change the sums).
        """
        ys = self._y if self._y is not None else [self._item(d)[1] for d in self.days]
        pos = sum(int(y.sum()) for y in ys)
        neg = sum(y.size - int(y.sum()) for y in ys)
        if neg == 0:
            raise ValueError("the labels have no negative pixel; the loss weight is undefined")
        return pos / neg

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        if self._x is not None and self._y is not None:
            x, y = self._x[index], self._y[index]
        else:
            x, y = self._item(self.days[index])
        xs = np.asarray(x, dtype=np.float32)
        ys = np.asarray(y, dtype=np.float32)[None]
        if self.augment:
            if self.rng.random() < self.flip_prob:  # vertical (rows)
                xs, ys = np.flip(xs, axis=1), np.flip(ys, axis=1)
            if self.rng.random() < self.flip_prob:  # horizontal (columns)
                xs, ys = np.flip(xs, axis=2), np.flip(ys, axis=2)
        return torch.from_numpy(np.ascontiguousarray(xs)), torch.from_numpy(
            np.ascontiguousarray(ys)
        )
