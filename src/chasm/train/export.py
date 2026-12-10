"""Models as `model.safetensors` + `config.json`: the format published on Hugging Face.

A safetensors file holds only tensors (no pickle, nothing can run when it is loaded), so the
network shape travels in `config.json`: the `TrainParams`, the stage (`step`, `fade`) and the
input conventions. `load_model_dir` rebuilds that exact network with `CHRONNOS.at_stage` and fills
it from the file. The model keeps aliases (`*_fade` attributes, `module_list`) that share tensors;
`safetensors.torch.save_model`/`load_model` store each shared tensor once and restore the aliases.

Needs the `hf` extra (safetensors) plus torch; imported lazily by `chasm.train.compat`.
"""

import json
from pathlib import Path
from typing import Any

from chasm.data.sdo import WAVELENGTHS
from chasm.train import compat
from chasm.train import model as net
from chasm.train.params import TrainParams

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"
CONFIG_FORMAT = "chasm-swpc-model"
CONFIG_VERSION = 1


class ModelDirError(Exception):
    """A model folder is missing a file or its config is not ours."""


def is_model_dir(path: Path) -> bool:
    return path.is_dir() and (path / CONFIG_NAME).is_file() and (path / WEIGHTS_NAME).is_file()


def save_model_dir(
    out_dir: str | Path,
    model: net.CHRONNOS,
    params: TrainParams,
    *,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write `model.safetensors` and `config.json` into `out_dir` (created if needed)."""
    out = Path(out_dir)
    from safetensors.torch import save_model as _save_weights  # the `hf` extra

    out.mkdir(parents=True, exist_ok=True)
    config = {
        "format": CONFIG_FORMAT,
        "version": CONFIG_VERSION,
        "architecture": "CHRONNOS progressive U-Net",
        "params": json.loads(params.to_json()),
        "step": int(model.step),
        "fade": bool(model.fade),
        "input": {
            "channels": list(WAVELENGTHS),
            "size": params.max_resolution,
            "normalization": "chasm.prep.sdo.to_model_input: clip, asinh(0.005), x*2-1",
        },
        "output": "sigmoid probability of coronal hole, FITS (south-first) orientation",
        "extra": extra or {},
    }
    tmp = out / (WEIGHTS_NAME + ".part")
    try:
        _save_weights(model, str(tmp))
        tmp.replace(out / WEIGHTS_NAME)
    finally:
        tmp.unlink(missing_ok=True)
    (out / CONFIG_NAME).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", "utf-8")
    return out


def load_model_dir(path: str | Path, map_location: str = "cpu") -> net.CHRONNOS:
    """Rebuild the network from `config.json` and load `model.safetensors` strictly.

    `path` is the folder, or the `model.safetensors` or `config.json` inside it. The model is
    returned in eval mode.
    """
    from safetensors.torch import load_model as _load_weights  # the `hf` extra

    folder = Path(path)
    if folder.is_file():
        folder = folder.parent
    if not is_model_dir(folder):
        raise ModelDirError(f"{folder}: needs {CONFIG_NAME} and {WEIGHTS_NAME}")
    try:
        config = json.loads((folder / CONFIG_NAME).read_text("utf-8"))
        if config.get("format") != CONFIG_FORMAT:
            raise ModelDirError(f"{folder / CONFIG_NAME}: not a {CONFIG_FORMAT} config")
        if config.get("version") != CONFIG_VERSION:
            raise ModelDirError(f"{folder / CONFIG_NAME}: unsupported version {config['version']}")
        params = TrainParams.from_json(json.dumps(config["params"]))
        model = net.CHRONNOS.at_stage(params, int(config["step"]), bool(config["fade"]))
        missing, unexpected = _load_weights(
            model, str(folder / WEIGHTS_NAME), strict=False, device=map_location
        )
        # safetensors reports the BatchNorm step counters of aliased layers (stored once) as
        # "unexpected" because torch never lists them as missing; anything else is a real mismatch.
        unexpected = [k for k in unexpected if not k.endswith("num_batches_tracked")]
        if missing or unexpected:
            raise ModelDirError(
                f"weights do not fit the config: missing {sorted(missing)[:3]}, "
                f"unexpected {sorted(unexpected)[:3]}"
            )
    except ModelDirError:
        raise
    except Exception as exc:
        raise ModelDirError(f"Cannot load {folder}: {type(exc).__name__}: {exc}") from exc
    model.eval()
    return model


def is_model_path(path: Path) -> bool:
    """A safetensors model folder, or the `model.safetensors` / `config.json` inside one."""
    return is_model_dir(path) or path.suffix == ".safetensors" or path.name == CONFIG_NAME


def load_model_any(path: str | Path, map_location: str = "cpu") -> tuple[net.CHRONNOS, str]:
    """`compat.load_model`, plus safetensors folders (kind `"safetensors"`)."""
    path = Path(path)
    if not is_model_path(path):
        return compat.load_model(path, map_location)
    try:
        return load_model_dir(path, map_location), "safetensors"
    except ModelDirError as exc:
        raise compat.ModelFileError(str(exc)) from exc
