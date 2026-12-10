# Publishing CHASM-SWPC on Hugging Face

For maintainers. Users only need `chasm hf download` (see the README). Nothing here runs in the
installed CLI: the scripts are in `tools/hf/` and use the `hf-publish` extra
(`uv sync --all-extras` installs it). The `hf` CLI does the upload.

## What goes where

| Repo | Type | Content |
|---|---|---|
| `chopbeck/chasm-swpc` | dataset | six archives, one per Zenodo folder (`aia.tar`, `drawings.tar`, `tool_selections.tar`, `sam_masks.tar`, `chasm_swpc_1407_input_masks.tar`, `chasm_swpc_model_predictions.tar`), the `chasm_swpc_*_dates.txt` files, `parquet/days/` and `README.md` (the card) |
| `chopbeck/chasm-swpc-971`, `-1112`, `-1407` | model | `model.safetensors`, `config.json`, `README.md` |

`chasm hf download` pulls the archives and unpacks them into `./data`. Archives, not 21,000 loose files: the Hub rate-limits that many requests (a first attempt with loose files was stopped by it after 2,500 files). `datasets.load_dataset("chopbeck/chasm-swpc", "days")`
reads `parquet/days/`. The two copies hold the same days.

## Steps

All outputs go to `processed_data/hf/`. Nothing is written into `./data`.

1. Convert the raw 4096 px maps (needs the `sdo` extra; takes a while):
   `chasm prep sdo data --raw --out processed_data/aia_fixed`
2. Pack the six archives (about 11 GB, a few minutes):
   `uv run python tools/hf/stage_files.py --fixed-dir processed_data/aia_fixed`
3. Build the Parquet table and the dataset card (about 7 GB; use `--limit 8` for a trial):
   `uv run python tools/hf/build_parquet.py --fixed-dir processed_data/aia_fixed`
4. Convert the models (checked against the originals):
   `uv run python tools/hf/export_models.py`
5. Log in once (`hf auth login`; the token stays in your user folder, chasm never reads it), then
   upload privately first:
   ```
   hf upload chopbeck/chasm-swpc processed_data/hf/dataset . --type dataset --private
   # after a layout change, also remove stale files: --delete "aia/*" --delete "drawings/*" ...
   hf upload chopbeck/chasm-swpc-1112 processed_data/hf/models/chasm-swpc-1112 . --private
   ```
   Repeat for 971 and 1407. `hf upload` resumes: run it again after an interruption.
6. Check from a clean folder: `chasm hf download --out processed_data/hf_check`,
   then `chasm train eval --model chopbeck/chasm-swpc-1112 --dataset 1112 --limit 3`. Private repos need
   `HF_TOKEN` or `hf auth login`.
7. Make the repos public in the repo settings when you are ready.

## Before you make them public

- Agree the CC BY-NC-SA 4.0 license for the data with the co-authors. The drawings are NOAA SWPC
  products and the maps come from NASA SDO (JSOC); the card credits both.
- The published predictions show horizontal bands on days whose 193 map was a raw 4096 px file
  (see `docs/training-data-findings.md`); the card says so.
- A free account gives best-effort public storage. The release is about 25 GB; if the upload is
  refused, ask Hugging Face for a storage grant (the dataset card is the application).
