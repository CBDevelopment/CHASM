"""Dataset and model cards (the README.md of each Hub repo), generated from measured facts."""

CITATION = r"""@misc{beck2025chasm,
  title         = {The CHASM-SWPC Dataset for Coronal Hole Detection \& Analysis},
  author        = {Beck, Cutter and Smith, Evan and Katuwal, Khagendra and Kafle, Rudra and Whitehill, Jacob},
  year          = {2025},
  eprint        = {2511.14044},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.IM}
}"""
PAPER_THRESHOLDS = {"971": 0.8976, "1112": 0.9328, "1407": 0.9308}
CHANNELS = "AIA 94, 131, 171, 193, 211, 304 and 335 in DN, HMI 6173 in Gauss"


def dataset_card(counts: dict[str, int], *, with_parquet: bool, replaced: int) -> str:
    configs = ""
    if with_parquet:
        configs = """configs:
- config_name: days
  default: true
  data_files:
  - split: train
    path: parquet/days/train-*.parquet
  - split: test
    path: parquet/days/test-*.parquet
"""
    return f"""---
license: cc-by-nc-sa-4.0
pretty_name: CHASM-SWPC
task_categories:
- image-segmentation
tags:
- astronomy
- solar
- coronal-holes
- sdo
size_categories:
- 1K<n<10K
{configs}---

# CHASM-SWPC

Eight-channel SDO maps ({CHANNELS}), a coronal-hole mask for each day, the NOAA SWPC
hand-drawn maps they come from, SAM masks, annotation files, and the predictions of the three
published models. Paper: <https://arxiv.org/abs/2511.14044>. Code: <https://github.com/CBDevelopment/CHASM>.

## Use

```python
from datasets import load_dataset
days = load_dataset("chopbeck/chasm-swpc", "days", split="test")   # {counts["1407"]} days, float32 maps
```

With the CLI (same layout as the Zenodo download, so every `chasm` command works on it):

```bash
chasm hf download --only dates --only aia --only masks   # unpacks aia.tar etc. into ./data
```

## Variants

| Variant | Days |
|---|---|
| 971 | {counts["971"]} |
| 1112 | {counts["1112"]} |
| 1407 | {counts["1407"]} |

Each variant is a subset of the next. The `days` table has one row per day of the 1407 variant
and the columns `in_971`, `in_1112`, `in_1407`. Split: months 1-10 train, months 11-12 test.

## Columns of `days`

| Column | Meaning |
|---|---|
| `maps` | float32 (8, 512, 512). Channels: {CHANNELS}. Physical units. FITS orientation (row 0 is south). |
| `mask` | uint8 (512, 512), coronal hole = 1. Already flipped to the orientation of `maps`. |
| `obs_time` | observation time of each channel (UTC, ISO) |
| `rsun_obs`, `rsun_px` | solar radius in arcsec and in pixels |
| `quality`, `sam_detected`, `true_chs` | annotation summary of the day |

Model input: clip to [0, vmax], asinh with a = 0.005, scale by the channel maximum, then x * 2 - 1
(`chasm.prep.sdo.to_model_input`).

## Notes

- {replaced} raw 4096 px maps of the original Zenodo release were converted to 512 px with
  `chasm prep sdo --raw`. Predictions in `chasm_swpc_model_predictions/` were made by the original
  authors on the original files; on days whose 193 map was a raw map they show horizontal bands.
- The files are in six `.tar` archives (`aia.tar`, `drawings.tar`, ...), one per folder of the Zenodo
  release. `chasm hf download` unpacks them into the same folders. `sam_masks/` and
  `tool_selections/` hold NumPy archives in the original layout.
- Drawings come from NOAA SWPC (via NGDC); maps from NASA SDO (JSOC). Please credit both.

## License

CC BY-NC-SA 4.0 (the paper's license). Code: GPL-3.0.

## Citation

```bibtex
{CITATION}
```
"""


BATCH_STATS_NOTE = """
**This model needs batch statistics.** Evaluate it with `--batch-stats` (BatchNorm in training
mode, one day per batch), which reproduces the authors' saved predictions; the stored BatchNorm
statistics do not. In Python: `ModelPredictor(model, batch_stats=True)`.
Paper (Table 4, threshold 0.5, full disk): accuracy 0.9718, TSS 0.7633, IoU 0.5227.
"""


def model_card(variant: str, params: int, size_mb: float) -> str:
    stats = BATCH_STATS_NOTE if variant == "971" else ""
    flag = " --batch-stats" if variant == "971" else ""
    return f"""---
license: gpl-3.0
library_name: pytorch
pipeline_tag: image-segmentation
datasets:
- chopbeck/chasm-swpc
tags:
- astronomy
- solar
- coronal-holes
- safetensors
---

# CHASM-SWPC {variant} model

Coronal-hole segmentation from eight SDO channels ({CHANNELS}), trained on the {variant}-day
variant of CHASM-SWPC. {params:,} parameters, {size_mb:.0f} MB. Architecture: the progressive
U-Net of CHRONNOS (Jarolim et al. 2021, doi:10.1051/0004-6361/202140640), trained at 512 x 512.

Paper threshold for this model: {PAPER_THRESHOLDS[variant]}.
{stats}
## Use

```bash
pip install 'chasm-2026[hf,train] @ git+https://github.com/CBDevelopment/CHASM'
chasm train eval --model chopbeck/chasm-swpc-{variant} --dataset {variant}{flag}
```

```python
from chasm.train.export import load_model_dir
from huggingface_hub import snapshot_download

model = load_model_dir(snapshot_download("chopbeck/chasm-swpc-{variant}"))   # eval mode
```

Input: (1, 8, 512, 512) float32 in [-1, 1] (`chasm.prep.sdo.to_model_input`). Output: sigmoid
probability, same orientation as the FITS maps. `config.json` holds the architecture.

## Citation

```bibtex
{CITATION}
```
"""
