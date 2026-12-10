# CHASM CLI

`chasm` runs the CHASM pipeline end to end: SWPC drawings, SAM masks, annotation, training masks,
SDO inputs, CHRONNOS training, and evaluation. Paper: arXiv 2511.14044. Findings and their impact on
the paper: `docs/training-data-findings.md`.

## Pipeline (from the paper)

```mermaid
flowchart TD
    subgraph SRC["Sources"]
        SWPC["SWPC hand drawings<br/>1,448 (2017, 2019, 2022, 2024)"]
        SDO["SDO imagery<br/>AIA 94/131/171/193/211/304/335 + HMI"]
    end

    subgraph ANN["Annotation (paper 3.1-3.3)"]
        SAM["SAM auto-segmentation<br/>chasm sam process-swpc"]
        GUI["Annotators select regions<br/>chasm gui"]
        MASK["Hough disk, crop, OR-merge,<br/>scale, pad to 0.1 R_sun<br/>chasm prep masks"]
    end

    subgraph INP["Inputs (paper 3.4)"]
        PRE["Preprocess to 512x512, north up<br/>chasm prep sdo (--raw for 4096 px)"]
        NORM["Clip, asinh stretch, x*2-1<br/>8-channel cube"]
    end

    subgraph DS["Dataset variants"]
        VAR["1407 all 8 maps exist<br/>1112 drop rejected days<br/>971 AIA maps taken together<br/>chasm prep dates"]
        SPLIT["Train Jan-Oct, test Nov-Dec"]
    end

    subgraph TRN["Training (paper 4, App. A)"]
        CH["CHRONNOS progressive U-Net<br/>8 px to 512 px, fade-in then fixed<br/>chasm train run"]
        RP["Runpod GPU pod<br/>chasm train run --remote / train import"]
    end

    subgraph EVL["Evaluation (paper 5, App. B)"]
        PR["Probability map per day<br/>chasm train predict"]
        THR["Optimize or search threshold<br/>accuracy, TSS, IoU, Dice"]
        EV["Full disk + central band<br/>chasm train eval"]
    end

    SWPC --> SAM --> GUI --> MASK
    SDO --> PRE --> NORM
    MASK --> VAR
    NORM --> VAR
    VAR --> SPLIT --> CH
    CH -.-> RP
    CH --> PR --> EV
    CH --> THR --> EV
```

## What the CLI does, by paper stage

| Paper stage | Command | Status | Evidence |
|---|---|---|---|
| Get data and models | `zenodo list/download`, `hf list/download`, `sam download` | Done | Zenodo: real downloads. `hf`: tested against a fake Hub; repos not yet published |
| SAM on drawings | `sam process-swpc` (local or `--remote`) | Done | 3-image job on a real pod, 2m22s, pod deleted itself |
| Annotate | `gui` | Done | Tests only; no real session logged |
| Import SAM output | `sam import` | Done | Masks in `processed_data/sam_masks/` |
| Selections to whole-disk masks | `prep masks` | Done | Hough finds 1,447 of 1,448 drawings. Mean IoU 0.838 vs Zenodo masks. |
| SDO to model input | `prep sdo` | Done | Normalization matches astropy to 3e-8 |
| Raw 4096 px to 512 px | `prep sdo --raw` | Done, partly validated | 174 days. Raw-193 days still score low (IoU ~0.24). |
| Dataset variants and split | `train list`, `train check` | Done | Counts from the date files (971/1112/1407) |
| Dataset variant construction | `prep dates` | Done, 1407 and 1112 reproduce exactly | 971 differs by 3 days (HMI-only time shift); see findings 3a |
| Published models load | `train eval --model` | Done | Restricted unpickler; 3 models; 99.5% agreement with provided predictions |
| Save predictions | `train predict` | Done | Maps match the provided files: 99.4% (1112), 95.7% (971) of pixels at 0.5 |
| Reproduce Tables 4-5 | `train eval --metrics pooled/paper` | Partly | Accuracy within 0.0014. TSS/IoU off 0.01-0.09. |
| Train CHRONNOS | `train run` | Done locally | Schedule matches Tables 12-13. CPU smoke run (64 px). Not run at 512 px. |
| Train on Runpod | `train run --remote`, `train import`, `job *` | Built | Offline tests only. No real pod run yet. |
| Optimize threshold | `train eval --threshold optimize` | Done | Our optimum ~0.89 vs paper 0.9328 |
| Paper-style evaluation | `train eval --threshold search`, `--per-image-csv`, `--latex` | Done | Matches the authors' result file exactly (1000 candidates, floor 0). See findings section 10. |
| Drawings from NGDC | `swpc list/download` | Built, not tested against the live service | Offline tests with mocked HTTP only |
| AIA/HMI from JSOC | `sdo plan/download` | Built, not tested against the live service | Offline tests with a fake `drms` client; the 512 px map equals `prep sdo --raw` |

## Still to port from the original code

Sources: `CHASM_2025/CHASM` and `D:\WPI\MQP\CoronalHoles`.

- [x] SWPC drawing download and PDF to JPG (`swpc_drawings_scraper.py`, `pdf2jpg.py`): `swpc`. Not run against NGDC yet.
- [x] JSOC download of AIA/HMI, WCS fix-up and resampling (`aia_imagery.py`): `sdo`. Not run against JSOC yet.
- [x] Dataset variants from tool selections: quality flags, time shift, missing wavelengths (`no_bad_days_model/`, `remaining_wavelengths/`): `prep dates`. 1407 and 1112 match the shipped lists; 971 has 3 extra days.
- [ ] SPoCA comparison and fine-tuning experiments (`experiment1/`, `fine_tuning_model/`).
- [ ] Data checks and plots (`stats/`, `scripts/`, `compare_original_processed_maps.py`).

## Open items

- [ ] Smoke run on a real pod (`--limit 16 --max-resolution 64 --max-hours 0.5`), then a measured cost.
- [ ] Resume a job that hit `--max-hours` (its checkpoint stays in `runs/<job>`).
- [ ] Raw-193 days: hard days, or a 193-specific conversion error?
- [ ] Copy converted 512 px files into `./data` (your decision; until then use `--extra-aia-dir`).
- [ ] Full 512 px training on a GPU, then compare with the published models.
- [ ] Try `swpc download` and `sdo download` once against the live services (a few days, `--limit`) and compare with `data/`.
- [ ] CPU-only prep jobs; `chasm doctor`; Slurm backend.
- [ ] Optional: upgrade `runpodctl` (2.11.0 uses a dead host; the wrapper does not need it).

Done and verified: Runpod volume, S3 keys and `.env` via `chasm runpod setup`; a real SAM job; the
pod self-deleted and `chasm job reap --dry-run` lists nothing.

## Command tree

Output rule: no command writes into the Zenodo folder (`./data`, `--data-dir`); only `zenodo download` and `hf download` do. Every other writer refuses such a path with exit 2 (`chasm/data/guard.py`, `ui.guard_output`) and defaults to `processed_data/`.

Same groups and order as `uv run chasm --help` (hidden aliases marked).

- chasm
    - gui
    - schema
    - zenodo
    - hf (list, download: --only GROUP, --out, --repo, --revision, --dry-run)
        - list
        - download
    - swpc
        - list (--year)
        - download (--year, --out [processed_data/drawings], --convert/--no-convert, --limit, --delay, --dry-run)
    - sdo
        - plan (--dates | --year, --drawings, --time, --tolerance-minutes, --out [processed_data/sdo], --limit)
        - download (as plan, plus --workers, --email, --keep-full, --force, --yes, --dry-run)
    - sam
        - list
        - download
        - process-swpc (--year, --limit, --remote)
        - import
    - job (provider-neutral; --provider, default $CHASM_PROVIDER, else runpod)
        - submit
        - wait
        - list (alias: ls)
        - status
        - logs
        - download (alias: pull)
        - cancel
        - reap
    - runpod
        - setup
        - gpus
        - upload
        - ship
        - volume
            - list (alias: ls)
            - create
    - train
        - list (--extra-aia-dir)
        - check (--extra-aia-dir)
        - eval (--model | --predictions, --threshold FLOAT|optimize|search, --search-months, --search-floor, --candidates, --per-image-csv, --latex, --metrics pooled|paper, --band, --compare-predictions, --batch-stats, --allow-skipped, --extra-aia-dir)
        - predict (--model, --out [processed_data/predictions/<model stem>], --dataset, --split test|train|all, --dates, --limit, --batch-size, --device, --force, --dry-run, --batch-stats, --allow-skipped, --extra-aia-dir, --cubes-dir)
        - run (--out, --dataset, --seed, --resume, --limit, --max-resolution, --device, --workers, --extra-aia-dir, --cubes-dir, --keep-all-stages, --dry-run, --yes; remote: --remote, --max-hours, --gpu, --provider, --volume-gb, --wait, --project)
        - import (JOB --out, --force, --provider)
    - prep
        - masks (--year, --dates, --limit, --zenodo-layout, --exclude-flagged, --force)
        - sdo (--year, --dates, --limit, --force, --raw [--calibrate --correction-table])
        - dates (--data-dir, --out, --selections, --max-spread, --use-flag, --strict, --dry-run)
