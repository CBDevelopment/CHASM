"""Loading the published CHASM-SWPC models, and our own checkpoints.

The published `.pt` files are PyTorch zip archives whose `data.pkl` pickles a whole
`nn.Module` from the original code base (`src.MultiChannelCHDetection.chronnos.train.model`).
Loading that with plain `torch.load(weights_only=False)` would run whatever the pickle says, so
`load_published_model` unpickles through an allowlist instead: the old class names are mapped
onto `chasm.train.model` and the only other globals admitted are the torch layers, the tensor
rebuild functions, `collections.OrderedDict` and `set` that the three published models use.
Anything else (`os.system`, `subprocess.Popen`, `eval`, ...) raises `UnsafeModelError` before it
can run. Our own checkpoints hold only tensors and plain values and load with
`weights_only=True`.

Python 3.12 syntax only (a pod may import this).
"""

import json
import types
import zipfile
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from chasm.data.restricted import allowlist_unpickler
from chasm.train import model as net
from chasm.train.params import TrainParams

CHECKPOINT_FORMAT = "chasm-train-checkpoint"
CHECKPOINT_VERSION = 1

# The module path the published pickles use, and the one of the public chronnos package.
_OLD_MODULES = ("src.MultiChannelCHDetection.chronnos.train.model", "chronnos.train.model")
_OUR_CLASSES: dict[str, type] = {
    cls.__name__: cls
    for cls in (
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
}
_TORCH_LAYERS: dict[tuple[str, str], Any] = {
    ("torch.nn.modules.conv", "Conv2d"): nn.Conv2d,
    ("torch.nn.modules.conv", "ConvTranspose2d"): nn.ConvTranspose2d,
    ("torch.nn.modules.batchnorm", "BatchNorm2d"): nn.BatchNorm2d,
    ("torch.nn.modules.activation", "LeakyReLU"): nn.LeakyReLU,
    ("torch.nn.modules.activation", "Sigmoid"): nn.Sigmoid,
    ("torch.nn.modules.dropout", "Dropout2d"): nn.Dropout2d,
    ("torch.nn.modules.padding", "ReflectionPad2d"): nn.ReflectionPad2d,
    ("torch.nn.modules.pooling", "AvgPool2d"): nn.AvgPool2d,
    ("torch.nn.modules.upsampling", "UpsamplingNearest2d"): nn.UpsamplingNearest2d,
    ("torch.nn.modules.container", "Sequential"): nn.Sequential,
    ("torch.nn.modules.container", "ModuleList"): nn.ModuleList,
}
_OTHER_GLOBALS: dict[tuple[str, str], Any] = {
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("torch._utils", "_rebuild_parameter"): torch._utils._rebuild_parameter,
    ("torch", "FloatStorage"): torch.FloatStorage,
    ("torch", "LongStorage"): torch.LongStorage,
    ("collections", "OrderedDict"): OrderedDict,
    ("builtins", "set"): set,
    ("__builtin__", "set"): set,  # protocol-2 pickles from Python 2 era code
}


class ModelFileError(Exception):
    """A model or checkpoint file is missing, malformed or not what it claims to be."""


class UnsafeModelError(ModelFileError):
    """The pickle in a model file references something outside the allowlist."""


def _resolve(module: str, name: str) -> Any:
    if module in _OLD_MODULES and name in _OUR_CLASSES:
        return _OUR_CLASSES[name]
    found = _TORCH_LAYERS.get((module, name)) or _OTHER_GLOBALS.get((module, name))
    if found is None:
        raise UnsafeModelError(f"Refusing to load model: blocked global {module}.{name}")
    return found


RestrictedUnpickler = allowlist_unpickler(_resolve)


def _restricted_pickle_module() -> types.ModuleType:
    """A stand-in for the `pickle` module that `torch.load(pickle_module=...)` accepts."""
    mod = types.ModuleType("chasm_restricted_pickle")

    def load(file: Any, **kwargs: Any) -> Any:
        return RestrictedUnpickler(file, **kwargs).load()

    mod.Unpickler = RestrictedUnpickler  # type: ignore[attr-defined]
    mod.load = load  # type: ignore[attr-defined]
    return mod


def load_published_model(path: str | Path, map_location: str = "cpu") -> net.CHRONNOS:
    """Load a published CHASM-SWPC model (a pickled whole module) through the allowlist.

    Returns a `CHRONNOS` in eval mode on `map_location`. Raises `UnsafeModelError` when the file
    references a global outside the allowlist, and `ModelFileError` for any other problem.
    """
    path = Path(path)
    if not path.is_file():
        raise ModelFileError(f"Model file not found: {path}")
    if not zipfile.is_zipfile(path):
        raise ModelFileError(f"{path.name}: not a PyTorch zip archive")
    try:
        # weights_only=False is what lets torch read a whole module; the restricted pickle module
        # is what keeps that safe, because every global in the file goes through `_resolve`.
        loaded = torch.load(
            path,
            map_location=map_location,
            pickle_module=_restricted_pickle_module(),
            weights_only=False,
        )
    except ModelFileError:
        raise
    except Exception as exc:
        raise ModelFileError(f"Cannot load {path.name}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(loaded, net.CHRONNOS):
        raise ModelFileError(f"{path.name}: expected a CHRONNOS model, got {type(loaded).__name__}")
    loaded.eval()
    return loaded


@dataclass
class Checkpoint:
    model: net.CHRONNOS
    params: TrainParams
    step: int
    fade: bool
    extra: dict[str, Any]
    trainer: dict[str, Any] | None = None  # optimizer / scheduler state of a resumable run


def save_checkpoint(
    path: str | Path,
    model: net.CHRONNOS,
    params: TrainParams,
    *,
    extra: Mapping[str, Any] | None = None,
    trainer: Mapping[str, Any] | None = None,
) -> Path:
    """Write our checkpoint atomically: state dict, params JSON, stage and JSON-able `extra`.

    The stage (`step`, `fade`) is read from the model so the architecture can be rebuilt.
    `trainer` holds tensors and plain values (optimizer and scheduler state dicts) for resuming.
    """
    path = Path(path)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "state_dict": model.state_dict(),
        "params": params.to_json(),
        "step": int(model.step),
        "fade": bool(model.fade),
        "extra": json.dumps(dict(extra or {}), sort_keys=True),
    }
    if trainer is not None:
        payload["trainer"] = dict(trainer)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> Checkpoint:
    """Read a checkpoint written by `save_checkpoint` (tensors and plain values only)."""
    path = Path(path)
    if not path.is_file():
        raise ModelFileError(f"Checkpoint not found: {path}")
    try:
        data = torch.load(path, map_location=map_location, weights_only=True)
        if data.get("format") != CHECKPOINT_FORMAT:
            raise ModelFileError(f"{path.name}: not a {CHECKPOINT_FORMAT} file")
        if data.get("version") != CHECKPOINT_VERSION:
            raise ModelFileError(
                f"{path.name}: unsupported checkpoint version {data.get('version')}"
            )
        params = TrainParams.from_json(data["params"])
        model = net.CHRONNOS.at_stage(params, int(data["step"]), bool(data["fade"]))
        model.load_state_dict(data["state_dict"])
        extra = json.loads(data.get("extra", "{}"))
    except ModelFileError:
        raise
    except Exception as exc:
        raise ModelFileError(f"Cannot load {path.name}: {type(exc).__name__}: {exc}") from exc
    trainer = data.get("trainer")
    return Checkpoint(
        model,
        params,
        int(data["step"]),
        bool(data["fade"]),
        extra,
        dict(trainer) if trainer else None,
    )


def load_model(path: str | Path, map_location: str = "cpu") -> tuple[net.CHRONNOS, str]:
    """Load a model for prediction: one of our checkpoints, else a published model.

    Returns `(model, kind)` with kind `"checkpoint"` or `"published"`; the model is in eval mode.
    A checkpoint saved in the middle of a fade-in cannot predict and is refused. Published files
    go through the restricted unpickler (`UnsafeModelError` for anything outside the allowlist).
    """
    path = Path(path)
    try:
        ckpt = load_checkpoint(path, map_location)
    except ModelFileError as first:
        if not path.is_file():
            raise
        try:
            return load_published_model(path, map_location), "published"
        except UnsafeModelError:
            raise
        except ModelFileError as second:
            raise ModelFileError(
                f"{path.name}: neither a chasm checkpoint ({first}) nor a published model "
                f"({second})"
            ) from None
    if ckpt.fade:
        raise ModelFileError(
            f"{path.name}: saved during a fade-in stage; use a fixed-stage checkpoint or "
            "final_model.pt"
        )
    ckpt.model.eval()
    return ckpt.model, "checkpoint"
