# CHASM-SWPC training data: findings from the port (December 2026)

Findings made while porting CHRONNOS training into this CLI and checking it against the published
Zenodo data and the paper (arXiv 2511.14044 v2). Everything here was measured on the Zenodo
download in `./data` unless a line says otherwise. Scripts that produced the numbers are not part of
the repo (they lived in a scratch folder); the commands that reproduce the checks are listed at the
end.

## Summary: impact on the paper

**BLUF:** Conclusions hold. Exact TSS/IoU in Tables 4-5 do not reproduce (off 0.01-0.09). Likely cause: 174 raw 4096 px days in the Zenodo data (unproven).

| Paper claim | Found | Status |
|---|---|---|
| Inputs are preprocessed 512x512 | 174 days have raw 4096x4096 AIA maps | Fails |
| Test set = 192 days (1112) | Date file: 194 | Differs |
| Thresholds optimized on train months | Table script uses Nov-Dec (test) | Text and code disagree |
| Central band [-400", +400"] | Equals columns 160:351 (within 0.0004) | Holds |
| Jan-Oct train, Nov-Dec test, no validation | Date files match | Holds |
| Training schedule (Tables 12-13) | Ported. Not yet trained at full size. | Holds |
| Masks from annotator selections | Confirmed. Stored flipped vs FITS. | Holds, needs note |

**Table 4 (1112 model, theta 0.5, full disk).** Paper: .9740 / .7811 / .5413.

| Day aggregation | Days | Acc | TSS | IoU | dTSS | dIoU |
|---|---|---|---|---|---|---|
| Pooled | 194 | .9749 | .7653 | .5534 | -.016 | +.012 |
| Per-day mean, empty days = 0 (table script) | 194 | .9749 | .7195 | .4966 | -.062 | -.045 |
| Per-day mean, days with TP only | 177 | .9749 | .7888 | .5443 | +.008 | +.003 |
| Pooled, 971 test days | 165 | .9752 | .7991 | .5660 | +.018 | +.025 |

Accuracy is within 0.0014 everywhere. 12 of the 17 zero-TP days are raw-193 days.

| Model | Ours (TSS / IoU) | Paper | dTSS | dIoU |
|---|---|---|---|---|
| 1407 | .7054 / .4693 | .7597 / .4985 | -.054 | -.029 |
| 971 | .6764 / .4617 | .7633 / .5227 | -.087 | -.061 |

| Optimized theta | Paper | Ours |
|---|---|---|
| 1112 | .9328 | ~.89 |
| 1407 | .9308 | ~.88 |
| 971 | .8976 | ~.88 |

**Raw days (174, 1407 model).**

| Group | Days | Agreement with provided | IoU ours | IoU provided |
|---|---|---|---|---|
| Raw not 193 | 134 | 98.8% | .591 | .584 |
| Raw 193 | 40 | 92.4% | .239 | .119 |

**Actions for the authors:** state the averaging method; replace the raw days in Zenodo (`chasm prep sdo --raw`); fix the 192/194 count; re-run Tables 4-5; state where thresholds were optimized.

**Unresolved:** whether the paper used corrected inputs; the threshold gap (largely closed for 1112 and 1407 by an IoU search on the training months, section 10); the 971 model's residual 98.5% agreement with its saved predictions (needs `--batch-stats`, section 11); low IoU on converted raw-193 days; no full-size GPU training yet.

Evidence follows.

## 1. Some FITS files are raw 4096x4096 maps, not the preprocessed 512x512

The Zenodo README says the AIA/HMI files "have had the preprocessing applied" (512x512, solar north
up, 0.1 solar radii of padding). That is true for most files, but not all.

- A preprocessed file is a tile-compressed 512x512 image, about 265 KB (AIA float32) per file. Raw ones
  are 4096x4096, about 12 MB.
- Counting files over 3 MB under `data/aia/`: **248 files** (2017: 54, 2019: 7, 2022: 173, 2024: 14).
  A stricter shape-based count by the M2 agent found **216 files covering 174 days** (2022: 127 days,
  2017: 45); the difference is files that are large for other reasons, so use shape, not size, when
  it matters.
- Of the 174 days: **140 are in CHASM-SWPC-1112** (111 train days, 29 test days) and 174 are in 1407.
  **None are in CHASM-SWPC-971**: the 1112 days that are not in 971 are exactly these days.
- Their headers show a solar radius of about 1620 px (`R_SUN`) instead of 232.73 px for the
  preprocessed frames. Some 512 px HMI files have no `R_SUN` at all; `read_solar_scale` falls back
  to `512 / 2.2` px.
- Consequence for the published predictions: on days where the 193 A map is raw, the provided
  predictions collapse (about 30 predicted pixels against a labelled region of 5,000-12,000), i.e.
  IoU = 0. 12 of the 17 test days with zero true positives are such days. The most likely
  explanation is that the published predictions for those days were produced from the raw files while
  the paper's tables used correctly prepared inputs. This is a hypothesis; the original per-day
  outputs would be needed to prove it.
- `chasm prep sdo --raw` converts these files (sunpy `prepMap` port, `sdo` extra). Header and level checks
  show the published 512 px AIA files are plain DN (no exposure normalization, no degradation correction):
  disk medians of converted raw maps match the neighbouring published days within 0.5% in every channel.
  The provided predictions on raw-193 days are visibly broken (horizontal bands), so they cannot serve as a
  reference there. Until the converted files are copied into the data folder,
  `chasm train eval` lists those days under `skipped` and exits 1 unless `--allow-skipped` is given.
  Dropping all 29 raw test days leaves exactly the 165 test days of the 971 variant.

### Raw converter: what the headers showed and how the converted files compare

- The 248 raw files are AIA Level-1 int16 4096x4096 maps (`LVL_NUM` 1, no `HISTORY` cards), stored
  south first, tile-compressed (`HCOMPRESS_1`). The preprocessed files are plain DN: not
  exposure-normalized and not degradation-corrected. Disk medians of converted raw maps match the
  neighbouring published days within 0.5 percent in every channel.
- The raw files are about 1.0 h later than the other channels of the same day: that is the
  1-hour tolerance in the definition of the 1407 and 1112 variants.
- Agreement of model predictions made from converted files with the provided predictions: normal days
  99.5 percent of pixels (the baseline); raw days, non-193 channel raw: 98.8 percent over 134 days;
  raw 193 channel: 92.4 percent over 40 days. IoU against the mask: 0.591 on the non-193 raw days
  (provided predictions 0.584); 0.239 on the raw-193 days (provided predictions 0.119).
- The provided predictions on raw-193 days are visibly broken (horizontal bands).
- **Unresolved:** converted raw-193 days still score IoU about 0.24 against about 0.6 elsewhere.
  Either those are hard days or something specific to the 193 channel is wrong in the conversion;
  not determined.
- The converted outputs live in a scratch folder and were **not** copied into `./data`; the user
  decides. Until then `--extra-aia-dir` (on `train list|check|eval|run`) overlays them without
  writing to `./data`.
- `prep sdo --raw --calibrate` exists (aiapy degradation correction and exposure division) but was
  tested only with a mocked aiapy call and does not match the Zenodo files, so it is not used.

## 2. Masks are vertically flipped relative to the FITS arrays

The published input masks (`chasm_swpc_1407_input_masks/512/*.npy`) are in image order (north up).
FITS arrays are stored south first. Checked on real days: the 193 A intensity inside the flipped mask
is about 0.3x the rest of the disk (coronal holes are dark), unflipped it is 0.7-0.95x; the provided
predictions correlate 0.91 with the flipped mask and 0.1-0.3 with the unflipped one; using unflipped
labels gives accuracy .934 and TSS .18.

Use `SdoDataset.read_label(date)` (it flips); `read_mask` returns the file as stored. The published
masks are `(512, 512, 1)` int16 with values {0, 1}; the model's training labels additionally go
through a block-mean to each stage resolution and a `>= 0.1` threshold.

## 3. Date files and test-set size

`chasm_swpc_{971,1112,1407}_dates.txt` are nested (971 within 1112 within 1407) and every listed day has
all eight FITS files and a mask. The paper's split is train = January-October, test = November-December.

| Variant | Days | Train | Test | Test per year 2017/2019/2022/2024 |
|---|---|---|---|---|
| 971 | 971 | 806 | 165 | 29 / 43 / 35 / 58 |
| 1112 | 1112 | 918 | 194 | 45 / 43 / 47 / 59 |
| 1407 | 1407 | 1170 | 237 | 59 / 61 / 57 / 60 |

The paper (Table 6) reports 192 test days for 1112 (57 in 2024). The date file gives 194 (59 in
2024). No rule that selects exactly 192 was found. The date files are treated as the source of
truth. Paper Table 1 also has inconsistent arithmetic in places (for example the 2022 row of the
1112 and 971 variants).

### 3a. Rebuilding the date files (`chasm prep dates`)

`chasm prep dates --data-dir data` derives the three lists from the 1,446 tool selections and the
SDO files, then compares them with the shipped files (about 20 s, no extras, nothing written under
`data/`). Run on the real data:

| Year | Annotated | No 8 maps | 1407 | Rejected | 1112 | Time-shifted | 971 | Shipped 971 |
|---|---|---|---|---|---|---|---|---|
| 2017 | 359 | 8 | 351 | 102 | 249 | 32 | 217 | 217 |
| 2019 | 365 | 0 | 365 | 98 | 267 | 0 | 267 | 266 |
| 2022 | 359 | 30 | 329 | 63 | 266 | 106 | 160 | 159 |
| 2024 | 363 | 1 | 362 | 32 | 330 | 0 | 330 | 329 |
| all | 1446 | 39 | 1407 | 295 | 1112 | 138 | 974 | 971 |

**Reproduced exactly:** 1407 (the 39 days missing a map, a raw 4096 px file counting as present) and
1112 (295 days removed on top). The rejection rule is: `Quality == "Bad"` (a region was flagged; one
flag removes the whole day) or `SAM Detected != True CHs` (fewer or more). That is the rule of
`paper_review/counts.ipynb`; the first pass (`no_bad_days_model/cleaning.ipynb`) used the stored
`All Detected` flag, which is wrong on 2017-01-24. The `All Detected` flag in the Zenodo selections
is already correct (True on 2017-01-24, 6 of 6), so with these files both rules give the same 1112
(`--use-flag` shows it; `flagQuirks` in `--json` lists any day where flag and counts disagree: none).
The email's "307 bad, 12 already missing" is the same 295 seen from the other side.

**Time shift, what it really was.** The email says 971 keeps days whose images are "within 1 minute".
The headers say something narrower. On 1,235 of the 1,407 days the seven AIA maps (`DATE-OBS`) agree to
within 13 seconds; on 172 days one or more AIA maps are about 60 minutes away from the others (one day
14.9 minutes), and nothing lies between 15 and 59 minutes. Those are the maps the authors fetched a second time, shifted
by an hour (`remaining_wavelengths/`: the initial download was incomplete on exactly those days).
The authors' `PRE_TIMESHIFT_DATES` (214 days, 175 of them inside 1407) contains all 172 (the 14.9 minute
day is 2022-08-05). HMI is not part of the rule: its
magnetograms differ from AIA by minutes on ordinary days and by 20 to 660 minutes on 35 days of
the derived 1112, of which 30 are in the shipped 971.

**Not reproduced: 3 days.** 2019-02-17, 2022-01-25 and 2024-11-27 are in the authors' time-shift list
(so absent from the shipped 971) but all seven AIA maps are within 12 seconds of each other. Only the HMI map is
odd (+4.5, +80.4 and -56.6 minutes from AIA), and ordinary 971 days have HMI offsets as large, so
no HMI rule separates them. 2019-02-17 and 2022-01-25 are also on the authors' list of days with NaN
values in the maps (`remove_days.py`), and 2022-01-25 is the day whose magnetogram was resampled by
hand (`copy_fits_to_data_dir.py`), so these are most likely days whose HMI file was re-downloaded. NaN scan (December 2026, all eight
maps of the 3 days against 12 random shipped-971 days): the HMI map of 2019-02-17 and 2022-01-25
holds 62,630 and 61,269 NaN pixels (about 23 % of 512x512), and no other map of any scanned day has
a NaN. 2024-11-27 has no NaN (it has raw 4096 px maps), so it stays unexplained.
The derived list therefore has 974 days; the shipped file is the 971 of the paper, and the
three days are listed by `chasm prep dates` as "only derived". The per-year counts in the email's
table for 2019, 2022 and 2024 (266, 159, 329) match the shipped list, not the derived one.

Unvalidated: the 59.9 minute shift is inferred from the headers and the authors' list, not from
a rerun of their download; and the earlier statement that the authors' 971 rule is "within 1 minute"
holds only for the seven AIA maps (spread at most 13 seconds on every day the rule keeps).

## 4. The model files

`data/chasm_swpc_models/CHASM_SWPC_*_model.pt` are PyTorch zip archives holding a **pickled whole
`nn.Module`** (not a `state_dict`), referencing the classes
`src.MultiChannelCHDetection.chronnos.train.model.{CHRONNOS, FromImageModel, ToMaskModel, CoreModel,
CombinedCoreModel, DownBlock, UpBlock, Conv2dBlock, ConvTranspose2dBlock}` plus standard
`torch.nn` layers. They are saved at `step=6`, `fade=False` (the final 512x512 model).

`chasm.train.compat.load_published_model` loads them through a restricted unpickler: only those
classes and an explicit list of `torch.nn` / `torch._utils` / `collections.OrderedDict` / `set` globals
are allowed, everything else raises `UnsafeModelError`. Seven gadget classes (`os.system`,
`subprocess.*`, `eval`, `exec`, `getattr`, `open`) are tested to be blocked. The ported model has
627 tensors and 67,438,225 parameters, and all three published models load with `strict` matching.

Running the published 1112 model on 10 test days gives about 99.5 % pixel agreement with the provided
predictions at threshold 0.5 (mean absolute difference 0.005); the 971 model agrees on only 95.7 %.
Cause found in section 11: its saved predictions were made with BatchNorm batch statistics
(`train eval/predict --batch-stats`).

## 5. The input normalization

The Zenodo FITS are exposure-normalized **physical units** (AIA in DN/s with small negative values, HMI in
gauss with both signs), not normalized. The model expects the CHRONNOS normalization applied at load
time: clip to [0, vmax], asinh stretch (`a = 0.005`), then `x * 2 - 1`, with per-channel vmax of
AIA 94: 445.5, 131: 981.3, 171: 6457.5, 193: 7757.31, 211: 6539.8, 304: 3756, 335: 915 and HMI 6173
linear on [-100, 100]. Implemented in `chasm.prep.sdo` (numpy only; checked against astropy's
`ImageNormalize` to 3e-8).

## 6. How the paper's statistics were (not) reproduced

### What the old code actually computes

- **The old training validation pass** (`chronnos/train/model.py`, `callback.py`, `metric.py`) is **not**
  the source of the paper's TSS. After each epoch it runs in `model.eval()` on the November-December
  days (batch size 1, 512 px), computes per-image IoU (smoothing 1e-6) and per-image accuracy
  **restricted to the hard-coded columns 160:351**, and averages over images. Labels are the
  block-reduced masks thresholded at `>= 0.1`, no flips. It has no TSS, no full-disk variant, and no
  threshold optimization.
- **The only TSS code in the old repo** is `CHASM/src/CHASM/stats/stats_helper.py`, run by
  `tables_from_raw_data.py`:
  - for each day, `pred > theta` and `gt > 0` over the **full 512x512 frame**; TP/FP/FN/TN;
    TSS = POD - FAR (0 if undefined), IoU = intersection / union (0 if the union is empty),
    accuracy; the table value is the **mean over days** (days with no true positives count as 0);
  - it iterates the whole predictions folder (all 1407 days) filtered by month;
  - threshold optimization: 200 percentiles of the flattened training predictions, score
    `(TSS + accuracy + IoU) / 3` on counts pooled over days, then the best theta is scored with the
    per-day mean; the script passes `training_months=[11, 12]`, i.e. it optimized on the test months
    (a TODO there doubts this);
  - it loads the truth masks raw, with no flip (the flip matters: see section 2).
- **The paper** (Appendix B) says thresholds were optimized on the training split (January-October),
  and the "central band" is [-400", +400"]. The header-derived band (about columns 157-355 across
  the years) and the old fixed columns 160:351 give the same numbers to within 0.0004.

### What `chasm train eval` reports

`--metrics pooled` (default): confusion counts pooled over all days, then accuracy, TSS, IoU.
`--metrics paper`: the table script's way (per-day, undefined values zero, mean over days, 200
threshold candidates). Orientation fix and band options as above.

### Results against the paper (1112 model, 194 test days, theta = 0.5, full disk)

| Variant | accuracy | TSS | IoU |
|---|---|---|---|
| Paper (Table 4) | .9740 | .7811 | .5413 |
| Pooled over days (default) | .9749 | .7653 | .5534 |
| Per-day mean, zero-filled (the table script) | .9749 | .7195 | .4966 |
| Per-day mean over the 177 days with TP > 0 | .9749 | .7888 | .5443 |
| Per-day mean, the 165 days of the 971 test set | .9752 | .7646 | .5223 |
| Pooled, the 165 days of the 971 test set | .9752 | .7991 | .5660 |

Other models at theta = 0.5 (194 days, per-day zero-filled, ours -> paper): 1407 .9701/.7054/.4693 ->
.9687/.7597/.4985; 971 .9723/.6764/.4617 -> .9718/.7633/.5227. Optimized thresholds come out at about
0.89 (1112), 0.88 (1407, 971) instead of the paper's 0.9328 / 0.9308 / 0.8976, and the optimum is flat
on the training days (score .9032 at 0.894 vs .8999 at 0.9328), so small differences in the training day
set move it.

### Conclusions

1. Accuracy reproduces to within 0.0014 everywhere; **TSS and IoU differ by 0.01-0.09** depending on how days
   are combined and which days are counted. No tested variant (pooled vs per-day, band vs full disk,
   flips, dilated/eroded labels, other day sets, other thresholds, optimizing on train vs test days)
   reproduces both Tables 4 and 5.
2. The paper's full-disk to band changes match **per-day** aggregation, but the absolute values sit
   about +.06 TSS / +.045 IoU above the per-day mean, as if about 16 days with TSS ~ 0 and IoU ~ 0 were
   absent from the average. Most of those days (12 of 17 with TP = 0) are the raw-193 A days of
   section 1. This is the leading explanation, not a proven one.
3. Not reproduced and unexplained: the 192 vs 194 test days, the optimized thresholds, the small
   accuracy offset, and the 971 model's residual 1.5 % disagreement with its own saved predictions (it needs `--batch-stats`, section 11).
4. Not tested: running the models in `train()` mode (it needs inference runs); fractional
   (block-mean) masks as originally used instead of the published binary ones.

### Reproducing the checks

```
uv run chasm train check --dataset 1112 -d data
uv run chasm train eval --predictions data/chasm_swpc_model_predictions/predictions/CHASM_1112_predictions \
    --dataset 1112 --split test --threshold 0.5 --allow-skipped
uv run chasm train eval --predictions ... --dataset 1112 --split test --metrics paper --allow-skipped
uv run chasm train eval --model data/chasm_swpc_models/CHASM_SWPC_1112_model.pt --dataset 1112 \
    --split test --limit 10 --compare-predictions data/chasm_swpc_model_predictions/predictions/CHASM_1112_predictions
```

(Exact flag spellings: `uv run chasm train eval --help`.)

## 7. Other facts that matter later

- **Regenerating masks from annotations** (`chasm prep masks`): disk detection with Hough circles finds
  1,447 of 1,448 drawings (the one failure is a blank page). Against the Zenodo masks the mean IoU is
  0.838 (median 0.870). 40 days, including the worst ten, have a Zenodo mask about 28 % smaller in area
  than ours, which fits a circle about 15 % larger in the original Hough step; the rest is centre
  jitter of a few pixels (a per-day best shift of up to 6 px would lift the mean to about 0.947). The
  Zenodo masks remain the reference for training; regenerated masks are for new annotations.
- **Drawings:** one drawing (`boul_neutl_fd_20220323_0721`) has EXIF orientation 6; the shared loader
  applies it. 39 annotated drawings have no Zenodo mask.
- **The arXiv abstract page still shows "1,111"** dataset figures while the v2 text says 1,112.

## 8. Local training (M3): what was built and measured

`chasm train run` ports the old `Trainer` (progressive stages 8 -> 512, fade-in then fixed per
resolution, alpha ramp per batch, Adam(1e-3, betas 0/0.99, wd 1e-8), ExponentialLR 0.5 once per
resolution, BCE with `norm = sum(y)/sum(1-y)` over the stage's training labels). Facts worth keeping:

- **Input order.** The old pipeline normalized at 512 px and block-averaged the normalized cube
  (`convertMaps`), the labels are block-averaged and thresholded at 0.1 (`convertMasks`,
  `MaskDataset`); the dataset does the same, with the flipped label (section 2).
- **`add_param_group` quirk reproduced and tested.** New fade-in blocks get Adam's default lr
  (1e-3), not the decayed one: the stage learning rates were `[5e-4, 1e-3]` at 16 px,
  `[2.5e-4, 5e-4, 1e-3]` at 32 px, `[1.25e-4, 2.5e-4, 5e-4, 1e-3]` at 64 px (smoke run below). Kept as
  the default (`--legacy-param-group-lr`); `--decayed-param-group-lr` gives the new blocks the decayed lr.
- **The old code crashes with one epoch** (`np.diff` of a one-element ramp); the port does not.
- The loss weight `norm` shrinks with resolution because more of the frame is background:
  0.124 at 8 px, 0.093 at 16, 0.068 at 32, 0.055 at 64 (16 days of 971).
- Seed: none is fixed by default (as in the paper), one is drawn and recorded; a seeded run
  resumed at a stage boundary ends with exactly the weights of an uninterrupted run (tested).

### Smoke run (CPU, real data, 971 variant, outputs not in the repo)

`train run --dataset 971 --limit 16 --max-resolution 64 --device cpu --seed 0`: 16 train days (971
has no raw days, 0 skipped), 7 stages, 66.9 M parameters, total 2577 s (43 min). Wall time per
stage (seconds per iteration): 8 px fixed 82 s (0.82), 16 fade 258 s (2.6), 16 fixed 280 s (2.8),
32 fade 449 s (4.5), 32 fixed 438 s (4.4), 64 fade 531 s (3.3), 64 fixed 526 s (3.3). Peak memory of the process
about 2.2 GB (measured on a short repeat; the cached data of 16 days is 70 MB). Checkpoints:
a stage checkpoint with optimizer state is 805 MB, `final_model.pt` 268 MB. Mean training loss
per epoch fell within every fixed stage (8 px 0.159 -> 0.012; 16 px 0.097 -> 0.023; 32 px 0.098 -> 0.017;
64 px 0.013 -> 0.007) and jumps at the start of each fade-in's last epochs, when the freshly
initialized path takes over (alpha near 1). `train eval --model final_model.pt` on 3 test days at
threshold 0.5 loads it (modelKind `checkpoint`) and scores accuracy 0.953, TSS 0.27, IoU 0.21 (full
frame): a 16-day, 64-px model, only a proof that the checkpoint works.

### Cost estimate (not measured on a GPU)

Counting convolution multiply-adds of the real network: one 512 px training iteration (batch 1) is
about 0.16 TFLOP (forward + backward), one 64 px iteration (batch 8) about 0.76 TFLOP; the whole
paper schedule on the 918 train days of the 1112 variant is about 53 PFLOP, of which the two 512 px
stages are 2.9 PFLOP. This CPU sustained about 0.23 TFLOP/s in the smoke run, so a full run would take
about 60 h here. An A100 or A40 class GPU at an assumed 5-10 TFLOP/s effective fp32 would need about
1.5-3 h of arithmetic; allowing for the low utilization of batch-1 512 px stages and small stages, a
full run is plausibly 3-8 GPU-hours and the 512 px stages alone 0.3-0.8 h. This is an estimate from
FLOP counts and the CPU measurement, not a GPU measurement; measure a short GPU run before committing.

### Remote run sizing (computed offline from the local files, not measured on a pod)

`chasm train run --dataset 1112 --remote --dry-run` on the local `./data` (no `--extra-aia-dir`): the
train split has 918 days, 807 are usable and 111 are raw 4096 px days that are left out (so the
remote run, like the local one, trains on 807 days unless converted maps are supplied). A run
needs 6456 map files (about 1.5 GiB, FITS are compressed) and 807 masks (about 404 MiB), 2.05 GB in
all, plus the day list. The model is 66.9 M parameters whatever `--max-resolution` is (the wide
early blocks dominate), so the 805 MB stage checkpoint and 268 MB final model also hold for a 64 px
smoke run. A run's footprint on the volume is budgeted as data + 2 x 805 MB (the old checkpoint
stays until the new one is saved) + 268 MB + 5 MB + 150 MB margin = about 4.1 GB for the full 1112
run and about 2.1 GB for the 16-day smoke run; the current 10 GB volume (2.74 GB used by the SAM
checkpoint, drawings and small files) holds either.

## 9. Facts from the original research folders (`D:\WPI\MQP`, `CHASM_2025/CHASM`)

Read-only check of the authors' own scripts and files. These settle some open points above.

| Question | What the original files show |
|---|---|
| Which days did the optimized threshold use? | `experiment2/threshold_search.py` loads the validation months `[11, 12]`, so it optimizes on the **test** months. The paper text says training months. |
| How does it score a threshold? | Pooled pixel counts over all days, one best threshold **per metric** (TSS, accuracy, IoU, Dice). Candidates are percentiles of the pooled model outputs: the script default keeps outputs >= 0.5, but the runs behind the result files used `min_threshold = 0.0` (so TSS peaks at 0.001); 200 candidates, or 1000 in a second run. |
| Result files | `CHASM1110_results.txt` (237 images): IoU best at 0.8766 (200 candidates) and 0.8933 (1000). Accuracy best at 0.9594 and 0.9534. TSS best near 0.001. |
| Are the masks flipped? | Yes. Both `threshold_search.py` and `generate_csv_from_npy_folders.py` call `np.flipud` on the mask. |
| Central band | `filter_mask[:, 160:351]` in `generate_csv_from_npy_folders.py`. |
| How are the tables made? | `generate_csv_from_npy_folders.py` writes one row of metrics per image. `create_table.py` keeps Nov-Dec rows and takes the pandas mean (threshold 0.9 in the script). |
| Test days | The authors' own folders hold 194 Nov-Dec days for the "1111" model, 165 for "970" and 237 for 1407. No file gives 192. |
| 1111 vs 1112 | The "1111" mask folder equals the 1112 date list minus 2017-01-24. The draft email `paper_review/dataset_count_correction_email.md` says that day was wrongly flagged (`All Detected` = False, but quality Good). It also says "967" was a typo for 970, and the correct sizes are 1112 and 971. |
| Funnel | 1446 days tool-annotated - 39 missing a wavelength = 1407. 1407 - 295 quality-filtered = 1112. 1112 - 141 pre-time-shift = 971. |
| How were AIA maps made? | `aia_imagery.py` downloads from JSOC, then runs `prepMap` (rotate, recenter, scale to 1.1 R_sun, cubic). It applies no exposure normalization and no degradation correction. This matches our finding that the files are plain DN. The code keeps the full-size file and writes a resampled copy. A day that was never resampled would stay 4096 px. This is a likely origin of the raw days (not proven). |

Consequence for the paper: the threshold and test-day statements in the paper text do not match the
authors' own scripts and folders (test months used for the threshold, 194 days).


## 10. Paper-style evaluation and `train predict` (measured December 2026)

New: `chasm train predict` saves one probability map per day; `chasm train eval --threshold search
[--search-months 11,12] [--search-floor 0|0.5] [--candidates 200|1000] [--per-image-csv F] [--latex F]`
reproduces the authors' scripts (`threshold_search.py`, `generate_csv_from_npy_folders.py`,
`create_table.py`, `csv_to_latex_table.py`). The search is tested against a copy of the authors' code.
All numbers below are from the provided Zenodo predictions, full frame, pooled counts.

**Our maps against the provided ones** (`train predict --split test --limit 10 --device cpu`, shape
and dtype identical: float32 512x512): 1112 model 99.42% of pixels on the same side of 0.5 (9 days;
the tenth is a raw day), mean |diff| 0.0059; 971 model 95.67%, mean |diff| 0.042 (worst days 90%;
the 2022 and 2024 days 97-99.5%, the 2017 and 2019 days 90-93%).

**Reproducing the authors' result file exactly.** The file `CHASM1110_results.txt` comes from a run with
`min_threshold = 0.0`, not 0.5. With the provided 1112 predictions on the 237 days of the 1407 test
split, months 11,12, floor 0, 1000 candidates, we get the authors' numbers digit for digit:
IoU 0.5521 at 0.8933, accuracy 0.9780 at 0.9534, TSS 0.8180 at 0.0009, Dice 0.7114, with the same
TP/FP/FN/TN (IoU: 1753612, 671811, 750980, 58951725). At 200 candidates we get IoU 0.5519 at 0.8746
(authors 0.5520 at 0.8766), accuracy 0.9778 at 0.9374 (0.9779 at 0.9594); the 200-candidate file
cannot be reproduced exactly (the 1000 one can), so that run probably used slightly different outputs.
The coarse grid is why 200 and 1000 candidates give different optima: with floor 0 only a few of the
candidates lie above 0.5.

**Optimal thresholds (IoU = Dice optimum, 200 candidates, floor 0.5; 1000 candidates in brackets).**

| Model | Search on Nov-Dec (authors' script) | Search on Jan-Oct (paper text) | Paper |
|---|---|---|---|
| 1112 (194 test, 918 train days) | 0.887 (0.886) | 0.942 (0.942) | 0.9328 |
| 1407 (237, 1170) | 0.880 | 0.933 (0.932) | 0.9308 |
| 971 (165, 806) | 0.915 | 0.937 (0.938) | 0.8976 |

With floor 0 and 200 candidates: 1112 0.9135 (Nov-Dec) and 0.9459 (Jan-Oct). TSS alone peaks at
the lowest thresholds (0.001) when the floor is 0 and at 0.5 when the floor is 0.5; accuracy peaks at
0.945-0.96.

**Does the gap close?** For the IoU/Dice optimum on the training months, mostly yes. Earlier we got
about 0.89 because we maximized mean(accuracy, TSS, IoU), a different target. The IoU optimum on
Jan-Oct is 0.933 (1407, paper 0.9308) and 0.942 (1112, paper 0.9328). The optimum is flat: on the
1112 training days the pooled IoU is 0.7999 at the paper's 0.9328 and 0.8009 at the optimum; for 1407
it is 0.7867 at both. For 971 it does not close (0.937 against 0.8976; IoU 0.7772 at the paper's value
against 0.7883), and the 971 predictions are the ones that disagree with our model run. Searching on
the test months (as the authors' script does) gives 0.88-0.915, further from the paper than searching
on the training months. So the paper's thresholds are consistent with a per-metric IoU search on the
training months for 1112 and 1407, not with the test-month search its own script runs. Not shown: which
metric the paper optimized (it lists one threshold per model).

**Per-image tables** (1112 provided predictions, 194 test days, threshold 0.887, the IoU optimum on
Nov-Dec): mean IoU 0.520, accuracy 0.980, Dice 0.646, TSS 0.653 (central band columns 160:351:
0.522, 0.965, 0.653, 0.643). Dice is undefined on days without prediction and label and, as in the
authors' `create_table.py` (pandas `mean`), such days leave only the Dice mean.

Memory: `--search-floor 0` keeps every pixel of the searched days (about 5 bytes each, a sorted copy
while searching): 1170 train days of the 1407 variant need several GB. The default floor 0.5 needs
little.

## 11. Re-running the three published models on the converted data (December 2026)

Command: `chasm train eval --model data/chasm_swpc_models/CHASM_SWPC_<v>_model.pt --dataset <v>
--extra-aia-dir processed_data/aia_fixed --threshold search --per-image-csv ... --latex ...`. All
248 raw maps were converted with `chasm prep sdo --raw`, so every test day is scored (none
skipped). Threshold: IoU optimum over the training months (floor 0.5, so 0.5 is the lowest
candidate). Files: `processed_data/results/eval_<v>.{txt,csv,tex}`.

| Model | Test days | Searched IoU threshold | Mean IoU (full) | Mean accuracy | Mean Dice | Mean TSS |
|---|---|---|---|---|---|---|
| 971, stored BatchNorm statistics | 165 | 0.5 (lowest candidate) | 0.188 | 0.965 | 0.285 | 0.224 |
| 971, `--batch-stats` | 165 | 0.9364 | 0.532 | 0.980 | 0.669 | 0.666 |
| 1112 | 194 | 0.9364 | 0.521 | 0.980 | 0.650 | 0.621 |
| 1407 | 237 | 0.8846 | 0.443 | 0.975 | 0.572 | 0.538 |

- The 1112 numbers agree with the provided predictions (section 10: IoU 0.520, accuracy 0.980).
- **The 971 model needs BatchNorm batch statistics (`--batch-stats`).** With its stored running
  statistics it scores far below the other two (IoU 0.188). Normalizing each day with its own
  statistics (BatchNorm in training mode, one day per batch, stored statistics untouched) gives
  mean IoU 0.481 at threshold 0.5 on the 165 test days; the authors' saved predictions give 0.498 on
  the same days, and the stored-statistics run gives 0.188. Pixel agreement with the saved predictions rises from 92-97% to 98-99%
  per day (first 8 test days: 98.5% at one day per batch; larger batches fit slightly worse). The
  residual difference (mean |diff| 0.015, against 0.006 for 1112) is not explained. The IoU search on
  the training months then gives 0.9364 (the provided predictions gave 0.937; the paper lists
  0.8976). The 1112 and 1407 models do not need the flag: their stored statistics reproduce their
  saved predictions to 99.4%. The 971 test set (165 days) is not the 1112 one (194), so
  its IoU is not comparable to theirs row by row.
- The 1407 IoU optimum (0.8846) is lower than the paper's 0.9308, unlike section 6, which found
  0.933 on the provided predictions. The difference is the inputs: here every day, including the
  converted ones, is scored from the FITS maps.
