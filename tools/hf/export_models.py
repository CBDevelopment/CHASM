"""Convert the published `.pt` models to safetensors folders ready for `hf upload`.

    uv run python tools/hf/export_models.py

Reads `data/chasm_swpc_models`, writes `processed_data/hf/models`. Each model becomes the
folder `<out>/chasm-swpc-<variant>` with `model.safetensors`, `config.json` and `README.md`. The
conversion is checked: the new folder must give the same output as the original pickle.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

import cards
from chasm.data.guard import ensure_outside_data
from chasm.train import compat, export
from chasm.train.params import TrainParams


def convert(pt_path: Path, out_dir: Path, variant: str) -> Path:
    """Write one model folder; raise `AssertionError` if the copy computes something else."""
    original = compat.load_published_model(pt_path)
    params = TrainParams()
    folder = export.save_model_dir(
        out_dir, original, params, extra={"variant": variant, "source": pt_path.name}
    )
    copy = export.load_model_dir(folder)
    x = torch.from_numpy(np.random.default_rng(0).uniform(-1, 1, (1, 8, 512, 512))).float()
    with torch.no_grad():
        a, b = original.eval()(x), copy.eval()(x)
    assert torch.equal(a, b), f"{pt_path.name}: safetensors copy differs from the original"
    size_mb = (folder / export.WEIGHTS_NAME).stat().st_size / 1e6
    n_params = sum(p.numel() for p in original.parameters())
    (folder / "README.md").write_text(cards.model_card(variant, n_params, size_mb), "utf-8")
    return folder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("processed_data/hf/models"))
    args = parser.parse_args(argv)
    ensure_outside_data(args.out, args.data_dir)
    status = 0
    for variant in ("971", "1112", "1407"):
        pt = args.data_dir / "chasm_swpc_models" / f"CHASM_SWPC_{variant}_model.pt"
        if not pt.is_file():
            print(f"missing {pt}", file=sys.stderr)
            status = 1
            continue
        folder = convert(pt, args.out / f"chasm-swpc-{variant}", variant)
        print(f"{variant}: {folder}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
