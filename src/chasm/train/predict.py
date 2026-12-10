"""Running a CHRONNOS model on a day's input cube (torch)."""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import torch

from chasm.data.errors import DataError
from chasm.data.npz import save_npy
from chasm.train.model import CHRONNOS

log = logging.getLogger(__name__)
SIZE = 512


def resolve_device(spec: str | None = None) -> str:
    """`None`/"auto" -> cuda if available else cpu; otherwise validate and pass through."""
    if spec is None or spec == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    try:
        dev = torch.device(spec)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid device {spec!r} (try cpu, cuda, cuda:0)") from exc
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"Device {spec!r} requested but CUDA is not available")
    return str(dev)


class ModelPredictor:
    """Callable `(8, H, W)` cube in [-1, 1] -> `(H, W)` probabilities, in eval mode, no grad.

    The model gets the cube as is (the `x * 2 - 1` scaling is part of `to_model_input`) and its
    sigmoid output is returned unthresholded and without any outside-disk zeroing.
    """

    def __init__(self, model: CHRONNOS, device: str = "cpu", batch_stats: bool = False) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.batch_stats = batch_stats
        if batch_stats:
            # BatchNorm normalizes each day by its own statistics (training-mode BatchNorm, one day
            # per batch) and leaves the stored running statistics alone (momentum 0).
            for module in self.model.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.train()
                    module.momentum = 0.0

    def predict_batch(self, cubes: Sequence[npt.NDArray[Any]]) -> list[npt.NDArray[np.float32]]:
        """One `(H, W)` probability map per `(8, H, W)` cube, run together in eval mode."""
        stack = np.stack([np.ascontiguousarray(c, dtype=np.float32) for c in cubes])
        batch = torch.from_numpy(stack).to(self.device)
        with torch.no_grad():
            # batch statistics depend on what is in the batch: one day at a time
            parts = (
                [self.model(batch[i : i + 1]) for i in range(len(batch))]
                if (self.batch_stats)
                else [self.model(batch)]
            )
        maps = torch.cat(parts)[:, 0].float().cpu().numpy()
        return [np.asarray(m, dtype=np.float32) for m in maps]

    def __call__(self, cube: npt.NDArray[Any]) -> npt.NDArray[np.float32]:
        return self.predict_batch([cube])[0]


class BatchPredictor(Protocol):
    def predict_batch(self, cubes: Sequence[npt.NDArray[Any]]) -> list[npt.NDArray[np.float32]]: ...


@dataclass
class PredictRun:
    written: list[str] = field(default_factory=list)
    existing: list[str] = field(default_factory=list)  # a map was already there (kept)
    failed: dict[str, str] = field(default_factory=dict)  # date -> why no map was written


def prediction_path(out_dir: str | Path, date: str) -> Path:
    """`<out>/<YYYY-MM-DD>.npy`, the name `train eval --predictions` and the Zenodo files use."""
    return Path(out_dir) / f"{date}.npy"


def predict_days(
    load_cube: Callable[[str], npt.NDArray[Any]],
    predictor: BatchPredictor,
    days: Sequence[str],
    out_dir: str | Path,
    *,
    batch_size: int = 2,
    force: bool = False,
    on_day: Callable[[str], None] | None = None,
) -> PredictRun:
    """Save the probability map of every day in `days` as `<out_dir>/<date>.npy`.

    The map is the model's sigmoid output as float32 `(512, 512)`, in the orientation of the FITS
    maps, unthresholded and not zeroed outside the disk: exactly what `train eval --model` scores.
    Days whose map exists are kept unless `force`. A day whose cube cannot be read, or a batch the
    model cannot run, is recorded in `failed` and the run carries on. Every file is written
    atomically (`.part`, then replace).
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    run = PredictRun()
    pending: list[tuple[str, npt.NDArray[Any]]] = []

    def flush() -> None:
        if not pending:
            return
        dates = [d for d, _ in pending]
        try:
            maps = predictor.predict_batch([c for _, c in pending])
            for date, probs in zip(dates, maps, strict=True):
                if probs.shape != (SIZE, SIZE):
                    run.failed[date] = f"the model returned shape {probs.shape}, not 512x512"
                    continue
                save_npy(prediction_path(out_dir, date), probs.astype(np.float32, copy=False))
                run.written.append(date)
        except (RuntimeError, ValueError, OSError, DataError) as exc:
            log.warning("batch %s..%s failed: %s", dates[0], dates[-1], exc)
            for date in dates:
                if date not in run.written:
                    run.failed.setdefault(date, f"{type(exc).__name__}: {exc}")
        pending.clear()

    for date in days:
        if not force and prediction_path(out_dir, date).is_file():
            run.existing.append(date)
        else:
            try:
                pending.append((date, np.asarray(load_cube(date), dtype=np.float32)))
            except DataError as exc:
                run.failed[date] = str(exc)
            if len(pending) >= batch_size:
                flush()
        if on_day:
            on_day(date)
    flush()
    return run
