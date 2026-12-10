"""Tiny CHRONNOS models and the old-code pickle layout, for the train tests (needs torch)."""

import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from chasm.train import model as net
from chasm.train.params import TrainParams

OLD_MODULE = "src.MultiChannelCHDetection.chronnos.train.model"
CLASSES = (
    net.CHRONNOS,
    net.FromImageModel,
    net.ToMaskModel,
    net.CoreModel,
    net.CombinedCoreModel,
    net.DownBlock,
    net.UpBlock,
    net.Conv2dBlock,
    net.ConvTranspose2dBlock,
)


def tiny_params(channels: int = 8) -> TrainParams:
    """Three stages (8, 16, 32 px) with a handful of feature maps: fast on a CPU."""
    return TrainParams(
        dims=(8, 6, 4), convs=(2, 2, 1), start_resolution=8, max_resolution=32, channels=channels
    )


def tiny_model(channels: int = 8, step: int = 2, seed: int = 0) -> net.CHRONNOS:
    """A fixed-mode tiny model at `step` with random BatchNorm statistics, in eval mode."""
    torch.manual_seed(seed)
    model = net.CHRONNOS.at_stage(tiny_params(channels), step, False)
    for mod in model.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            assert mod.running_mean is not None and mod.running_var is not None
            mod.running_mean.normal_(0.0, 0.2)
            mod.running_var.uniform_(0.5, 1.5)
    return model.eval()


@contextmanager
def old_code_layout() -> Iterator[None]:
    """Make our classes pickle under the module path of the original code base."""
    fake = types.ModuleType(OLD_MODULE)
    parts = OLD_MODULE.split(".")
    created: list[str] = []
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        if name not in sys.modules:
            sys.modules[name] = fake if i == len(parts) else types.ModuleType(name)
            created.append(name)
    original = {cls: cls.__module__ for cls in CLASSES}
    for cls in CLASSES:
        cls.__module__ = OLD_MODULE
        setattr(fake, cls.__name__, cls)
    try:
        yield
    finally:
        for cls, module in original.items():
            cls.__module__ = module
        for name in created:
            sys.modules.pop(name, None)


def write_old_style_model(path: Path, model: net.CHRONNOS) -> Path:
    """Save `model` as a whole pickled module, the way the published .pt files were made."""
    with old_code_layout():
        torch.save(model, path)
    return path


def random_cube(size: int = 512, channels: int = 8, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1, 1, (channels, size, size)).astype(np.float32)
