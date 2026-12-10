# CHASM: Coronal Hole Annotation using Semi-automatic Methods

The `chasm` command builds and uses the CHASM-SWPC dataset. It follows the pipeline in the paper:

> Beck, Smith, Katuwal, Kafle, Whitehill. *The CHASM-SWPC Dataset for Coronal Hole Detection & Analysis.*
> [arXiv:2511.14044](https://arxiv.org/abs/2511.14044)

Dataset: [Zenodo 21636135](https://zenodo.org/records/21636135) and [Hugging Face](https://huggingface.co/datasets/chopbeck/chasm-swpc). Models: [Hugging Face](https://huggingface.co/chopbeck). For the results, see the paper.

## Pipeline

```mermaid
flowchart TD
    SWPC["SWPC hand drawings"] --> SAM["SAM masks<br/>chasm sam process-swpc"]
    SAM --> GUI["Annotators select regions<br/>chasm gui"]
    GUI --> MASK["Whole-disk training masks<br/>chasm prep masks"]
    SDO["SDO: AIA + HMI"] --> PRE["512x512 input cubes<br/>chasm prep sdo"]
    MASK --> TRAIN["Train CHRONNOS<br/>chasm train run"]
    PRE --> TRAIN
    TRAIN --> EVAL["Score the model<br/>chasm train eval"]
```

## Install

You need [uv](https://docs.astral.sh/uv/) and Python 3.13.

```sh
uv sync --all-extras
uv run chasm --help
```

Do not use plain `uv sync`. It removes the extras.

To run `chasm` without `uv run`, install it as a tool:

```sh
uv tool install --editable ".[ml,train,gpu,gui]"
uv tool update-shell
chasm --help
```

On Windows, PyPI torch runs on the CPU only. Use Runpod for full training.
Open a new terminal after `update-shell`. Add `sdo` to the extras to convert raw AIA files.
`--editable` makes the command follow your source edits. After an extras change, add `--reinstall`.

## Use

Each command has a `--help` page with the options and more examples.

**1. Get the data.** Files go to `./data` (about 10 GB). Only `zenodo download` and `hf download` write into `./data`. All other outputs go to `processed_data/`.
Use one source. Both give the same folders, so every command below works with either.

```sh
uv run chasm zenodo download   # Zenodo
uv run chasm hf download       # Hugging Face (needs the `hf` extra)
```

The Hugging Face copy has the 248 raw 4096 px AIA maps already converted to 512 px, and the models as safetensors. `--only aia` (or `masks`, `drawings`, `selections`, `sam-masks`, `predictions`, `models`) fetches a part. Archives are unpacked and then deleted.

Or fetch drawings and SDO maps straight from NOAA and JSOC: `uv run chasm swpc download --year 2017` (to `processed_data/drawings`), then `uv run chasm sdo download --year 2017 --drawings processed_data/drawings --dry-run` (to `processed_data/sdo`).
These two are built but not yet tested against the live services (extras `swpc` and `jsoc`; `sdo download` needs your JSOC e-mail).

**2. Make SAM masks.** Skip this step if you use the Zenodo masks.

```sh
uv run chasm sam download vit_b
uv run chasm sam process-swpc data/drawings --year 2017
```

For a GPU on Runpod, add `--remote --max-hours 4`. Run `uv run chasm runpod setup` once first.

**3. Annotate.**

```sh
uv run chasm gui
```

From a git clone, build the web app once first: `cd web && npm install && npm run build`.
A wheel already contains it.

**4. Build the training inputs.**

```sh
uv run chasm prep masks data/drawings
uv run chasm prep sdo data
```

To rebuild the 1407, 1112 and 971 day lists from the annotations, run `uv run chasm prep dates --data-dir data`.

Some Zenodo AIA files are raw 4096 px maps. Convert them with `uv run chasm prep sdo data --raw -o processed_data/aia_fixed`. The Hugging Face copy needs no conversion.

**5. Train.** Start with a dry run. It prints the plan and writes nothing.

```sh
uv run chasm train run --dataset 1112 --out runs/1112 --dry-run
uv run chasm train run --dataset 1112 --out runs/1112
```

A full run needs a GPU. For Runpod, see `uv run chasm train run --help`.

**6. Score a model.**

```sh
uv run chasm train eval --model runs/1112/final_model.pt --dataset 1112
```

To score a published model, use its Hugging Face name (`--model chopbeck/chasm-swpc-1112`), or a file or folder in `data/chasm_swpc_models/`. To keep the maps, run `uv run chasm train predict --model MODEL.pt` (they go to `processed_data/predictions/<model file name>/`; `--out` changes it), then `train eval --predictions processed_data/predictions/<model file name>`.

## Without the CLI

You can use the Hugging Face files directly. The `hf` command (from `huggingface_hub`) downloads the same folders:

```sh
hf download chopbeck/chasm-swpc --repo-type dataset --local-dir data --exclude "parquet/*"
```

This gives six `.tar` files. Unpack each into a folder of the same name, for example `mkdir data/aia && tar -xf data/aia.tar -C data/aia`. `chasm hf download` does this for you.

In Python, `load_dataset("chopbeck/chasm-swpc", "days")` gives one row per day: the eight maps as float32 `(8, 512, 512)`, the mask, and the day's metadata. A model is a folder with `model.safetensors` and `config.json`. Load it with `chasm.train.export.load_model_dir(folder)`. The dataset card on the Hub lists every column. To redo the paper, follow steps 1 to 6 above.

## Help

| Question | Where |
|---|---|
| What does a command do? | `uv run chasm <command> --help` |
| Which commands exist? | `uv run chasm schema` or [src/CLI.md](src/CLI.md) |
| How do I set up Runpod? | `uv run chasm runpod setup` or [docs/runpod-setup.md](docs/runpod-setup.md) |
| What differs from the paper's data? | [docs/training-data-findings.md](docs/training-data-findings.md) |

## Develop

```sh
uv run pytest
uv run ruff check . && uv run ruff format .
uv run mypy
```

To add a command, see [.claude/skills/chasm-cli/SKILL.md](.claude/skills/chasm-cli/SKILL.md).

## Cite

```bibtex
@misc{beck2025chasm,
  title         = {The CHASM-SWPC Dataset for Coronal Hole Detection \& Analysis},
  author        = {Beck, Cutter and Smith, Evan and Katuwal, Khagendra and Kafle, Rudra and Whitehill, Jacob},
  year          = {2025},
  eprint        = {2511.14044},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.IM}
}
```

## License

Code: GNU GPL v3 (see [COPYING](COPYING)). The paper has its own license (CC BY-NC-SA 4.0 on arXiv).

## Acknowledgements

The detector in `src/chasm/train/` is a port of CHRONNOS
([MultiChannelCHDetection](https://github.com/RobertJaro/MultiChannelCHDetection), GPL v3).
Please cite: Jarolim et al. 2021, *Multi-channel coronal hole detection with convolutional neural
networks*, A&A 652, A13, [doi:10.1051/0004-6361/202140640](https://doi.org/10.1051/0004-6361/202140640).
