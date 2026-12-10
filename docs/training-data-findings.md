# CHASM-SWPC training data: findings from the port (December 2026)

We ported CHRONNOS training into this CLI. We checked the port against the Zenodo data and against the paper (arXiv 2511.14044, version 2). Unless a line says otherwise, we measured everything on the Zenodo download in `./data`. The scripts that made the numbers are not in the repository. They lived in a scratch folder. Section 6 lists the commands that reproduce the main checks. Section 13 compares every table of the paper with our evidence.

## Summary: impact on the paper

**BLUF:** The conclusions of the paper hold. The exact TSS and IoU values in Tables 4 and 5 do not reproduce. They differ by 0.01 to 0.09. We now know how the paper aggregated them: a per-day mean over 192 days (section 13). The most likely cause of the gap is the 174 raw 4096 px days in the Zenodo data. We did not prove this.

| Paper claim | What we found | Status |
|---|---|---|
| The inputs have the 512x512 preprocessing | 174 days have raw 4096x4096 AIA maps | Fails |
| The test set has 192 days (1112) | The date file has 194. Table A1 gives 45/43/47/57 days per year. The date file gives 45/43/47/59. | Differs. Cause unknown. |
| Table 1 counts | We reproduce them. The overlaps between the sets M, Q and T explain the arithmetic that looked wrong. | Holds |
| Tables 4 and 5 are per-day means | Table 4 equals the N-weighted mean of Table A1 for all four models, to 4 decimals. Table 5 equals Table A2 the same way. | Holds. The method is a per-day mean over 192 days. |
| All models run on the 1112 test set | The paper text says so. Our 971 and 1407 runs in sections 11 and 12 use their own test sets (165 and 237 days). | Our protocol differs |
| Thresholds optimized on the training months | The paper text says so. The authors' table script uses Nov-Dec (the test months). | Text and code disagree |
| Objective: mean of accuracy, TSS and IoU | Appendix B states it. Our pooled search and our per-day search on the training months both give about 0.89, not 0.93. | Not reproduced |
| Table B1 (best threshold per metric) | Table B1 contradicts Table 4 for the CHASM models. A per-metric optimum is lower than a Table 4 value. | Inconsistent in the paper |
| Central band [-400", +400"] | Equals columns 160:351 (within 0.0004) | Holds |
| Jan-Oct train, Nov-Dec test, no validation set | The date files match | Holds |
| Training schedule (Tables C1 and C2) | The code matches both tables exactly. We did not train at full size. | Holds |
| Masks come from annotator selections | True. The files hold the masks flipped against the FITS arrays. | Holds. Needs a note. |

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

| Optimized theta | Paper | Ours (mean of 3 metrics, pooled) | Ours (IoU only) |
|---|---|---|---|
| 1112 | .9328 | ~.89 | .942 |
| 1407 | .9308 | ~.88 | .933 |
| 971 | .8976 | ~.88 | .937 |

**Raw days (174, 1407 model).**

| Group | Days | Agreement with provided | IoU ours | IoU provided |
|---|---|---|---|---|
| Raw not 193 | 134 | 98.8% | .591 | .584 |
| Raw 193 | 40 | 92.4% | .239 | .119 |

**Actions for the authors:**
1. State the averaging method (per-day mean) and how days without true positives enter the mean.
2. List the 192 test days, and say why the date file has two more days in 2024.
3. Replace the raw days in Zenodo (`chasm prep sdo --raw`).
4. Re-run Tables 4 and 5 on proper inputs.
5. Check Table B1 against Table 4.
6. State the data and the objective of the threshold search.

**Unresolved:**
- Whether the paper used proper inputs (section 13.4).
- Why the paper's thresholds differ from the argmax of its stated objective (section 13.5).
- The residual 1.5% disagreement of the 971 model with its saved predictions. This model needs `--batch-stats` (section 11).
- The low IoU on converted raw-193 days.
- The two extra 2024 test days.
- No full-size GPU training yet.

Section 12 lists the open items and the state of the CLI and the Hub release. The evidence follows.

## 1. Some FITS files are raw 4096x4096 maps, not the preprocessed 512x512

The Zenodo README says that the AIA and HMI files "have had the preprocessing applied". The preprocessing gives 512x512 images, solar north up, with 0.1 solar radii of padding. This is true for most files, but not for all.

- A preprocessed file is a tile-compressed 512x512 image. It has about 265 KB (AIA float32). A raw file is 4096x4096 and has about 12 MB.
- Counting files over 3 MB under `data/aia/` gives **248 files** (2017: 54, 2019: 7, 2022: 173, 2024: 14).
- A stricter count by shape found **216 files that cover 174 days** (2022: 127 days, 2017: 45). The two counts differ because some files are large for other reasons. Use the shape, not the size, when it matters.
- Of the 174 days, **140 are in CHASM-SWPC-1112** (111 train days and 29 test days). All 174 are in 1407. **None are in CHASM-SWPC-971.** The 1112 days that are not in 971 are exactly these days.
- The headers of the raw files show a solar radius of about 1620 px (`R_SUN`). The preprocessed frames show 232.73 px. Some 512 px HMI files have no `R_SUN`. `read_solar_scale` then uses `512 / 2.2` px.
- On days where the 193 A map is raw, the provided predictions collapse. They hold about 30 predicted pixels, and the labelled region has 5,000 to 12,000 pixels. The IoU is 0. 12 of the 17 test days with zero true positives are such days.
- The most likely explanation: the authors made the published predictions for those days from the raw files, and the paper's tables used properly prepared inputs. This is a hypothesis. The original per-day outputs would prove it. Section 13.4 adds evidence for it.
- `chasm prep sdo --raw` converts these files (a sunpy `prepMap` port, `sdo` extra). Header and level checks show that the published 512 px AIA files are plain DN. They have no exposure normalization and no degradation correction. In every channel, the disk medians of converted raw maps match the neighbouring published days within 0.5%.
- The provided predictions on raw-193 days are visibly broken (horizontal bands). They cannot serve as a reference there.
- Until the converted files are in the data folder, `chasm train eval` lists those days under `skipped`. It exits with code 1 unless you give `--allow-skipped`. If you drop all 29 raw test days, exactly the 165 test days of the 971 variant remain.

### Raw converter: what the headers showed and how the converted files compare

- The 248 raw files are AIA Level-1 int16 4096x4096 maps (`LVL_NUM` 1, no `HISTORY` cards). The files run south first and use tile compression (`HCOMPRESS_1`).
- The preprocessed files are plain DN. They have no exposure normalization and no degradation correction.
- The raw files are about 1.0 h later than the other channels of the same day. This is the 1-hour tolerance in the definition of the 1407 and 1112 variants.
- We compared model predictions made from converted files with the provided predictions.
  - Normal days: 99.5% of pixels agree (the baseline).
  - Raw days with a raw non-193 channel: 98.8% over 134 days.
  - Raw days with a raw 193 channel: 92.4% over 40 days.
- IoU against the mask: 0.591 on the non-193 raw days (provided predictions: 0.584). 0.239 on the raw-193 days (provided predictions: 0.119).
- **Unresolved:** the converted raw-193 days still score an IoU of about 0.24, against about 0.6 elsewhere. Either these are hard days, or something specific to the 193 channel is wrong in the conversion. We did not determine which.
- The converted outputs live in a scratch folder. We did **not** copy them into `./data`. The user decides. Until then, `--extra-aia-dir` (on `train list|check|eval|run`) overlays them without a write to `./data`.
- `prep sdo --raw --calibrate` exists. It applies the aiapy degradation correction and the exposure division. We tested it only with a mocked aiapy call. It does not match the Zenodo files, so we do not use it.

## 2. Masks are vertically flipped relative to the FITS arrays

The published input masks (`chasm_swpc_1407_input_masks/512/*.npy`) use image order (north up). FITS arrays run south first. We checked this on real days:
- The 193 A intensity inside the flipped mask is about 0.3x the rest of the disk. Coronal holes are dark. Unflipped, the ratio is 0.7 to 0.95x.
- The provided predictions correlate 0.91 with the flipped mask and 0.1 to 0.3 with the unflipped mask.
- Unflipped labels give accuracy .934 and TSS .18.

Use `SdoDataset.read_label(date)`. It flips the mask. `read_mask` returns the file as stored. The published masks are `(512, 512, 1)` int16 with values {0, 1}. For training, the labels also go through a block-mean to each stage resolution and a `>= 0.1` threshold.

## 3. Date files and test-set size

`chasm_swpc_{971,1112,1407}_dates.txt` form a nest: 971 lies within 1112, and 1112 lies within 1407. Every listed day has all eight FITS files and a mask. The paper's split is train = January to October and test = November to December.

| Variant | Days | Train | Test | Test per year 2017/2019/2022/2024 |
|---|---|---|---|---|
| 971 | 971 | 806 | 165 | 29 / 43 / 35 / 58 |
| 1112 | 1112 | 918 | 194 | 45 / 43 / 47 / 59 |
| 1407 | 1407 | 1170 | 237 | 59 / 61 / 57 / 60 |

**The 192 against 194 discrepancy.** The paper never states the number 192 in the text. The number comes from the column N of Tables A1 and A2: 45, 43, 47 and 57 days, which sum to 192. An earlier version of this document cited a "Table 6". That table does not exist in version 2 of the paper. The date file gives 45, 43, 47 and 59 days. The two files differ only in 2024, by two days. We found no rule that selects 57 days in 2024. The authors' own folders hold 194 Nov-Dec days (section 9). We treat the date files as the source of truth.

**Table 1 of the paper (counts).** An earlier version of this document said that the arithmetic of Table 1 is inconsistent. This was wrong. The note of Table 1 says that the exclusion sets M, Q and T overlap. We reproduce the counts with this overlap (section 13.2).

### 3a. Rebuilding the date files (`chasm prep dates`)

`chasm prep dates --data-dir data` derives the three lists from the 1,446 tool selections and the SDO files. It then compares them with the shipped files. It takes about 20 s, needs no extras and writes nothing under `data/`. Result on the real data:

| Year | Annotated | No 8 maps | 1407 | Rejected | 1112 | Time-shifted | 971 | Shipped 971 |
|---|---|---|---|---|---|---|---|---|
| 2017 | 359 | 8 | 351 | 102 | 249 | 32 | 217 | 217 |
| 2019 | 365 | 0 | 365 | 98 | 267 | 0 | 267 | 266 |
| 2022 | 359 | 30 | 329 | 63 | 266 | 106 | 160 | 159 |
| 2024 | 363 | 1 | 362 | 32 | 330 | 0 | 330 | 329 |
| all | 1446 | 39 | 1407 | 295 | 1112 | 138 | 974 | 971 |

**Reproduced exactly:** 1407 and 1112.
- 1407: the 39 days that miss a map. A raw 4096 px file counts as present.
- 1112: 295 more days removed.
- The rejection rule is: `Quality == "Bad"` (an annotator flagged a region, and one flag removes the whole day) or `SAM Detected != True CHs` (fewer or more holes). This is the rule of `paper_review/counts.ipynb`.
- The first pass (`no_bad_days_model/cleaning.ipynb`) used the stored `All Detected` flag. That flag is wrong on 2017-01-24.
- The `All Detected` flag in the Zenodo selections is already right (True on 2017-01-24, 6 of 6). With these files, both rules give the same 1112. `--use-flag` shows this. `flagQuirks` in `--json` lists every day where the flag and the counts disagree. It lists none.
- The email's "307 bad, 12 already missing" is the same 295 seen from the other side.

**Time shift: what it really was.** The email says that 971 keeps the days whose images are "within 1 minute". The headers show something narrower.
- On 1,235 of the 1,407 days, the seven AIA maps (`DATE-OBS`) agree within 13 seconds.
- On 172 days, one or more AIA maps are about 60 minutes away from the others. On one day (2022-08-05) they are 14.9 minutes away. No day lies between 15 and 59 minutes.
- The authors downloaded those maps a second time and shifted them by an hour (`remaining_wavelengths/`). The first download was incomplete on exactly those days.
- The authors' `PRE_TIMESHIFT_DATES` (214 days, 175 of them inside 1407) contains all 172 days.
- HMI is not part of the rule. HMI magnetograms differ from AIA by minutes on ordinary days. On 35 days of the derived 1112 they differ by 20 to 660 minutes, and 30 of these days are in the shipped 971.

**Not reproduced: 3 days.** 2019-02-17, 2022-01-25 and 2024-11-27 are in the authors' time-shift list, so they are absent from the shipped 971. But all seven AIA maps of each day are within 12 seconds of each other.
- Only the HMI map is odd (+4.5, +80.4 and -56.6 minutes from AIA). Ordinary 971 days have HMI offsets as large, so no HMI rule separates them.
- 2019-02-17 and 2022-01-25 are also on the authors' list of days with NaN values in the maps (`remove_days.py`).
- 2022-01-25 is the day whose magnetogram the authors resampled by hand (`copy_fits_to_data_dir.py`).
- NaN scan (December 2026): we scanned all eight maps of the 3 days and 12 random shipped-971 days. The HMI map of 2019-02-17 has 62,630 NaN pixels. The HMI map of 2022-01-25 has 61,269 NaN pixels. Each is about 23% of the 512x512 frame. No other map of any scanned day has a NaN pixel.
- So these two days are most likely days whose HMI file the authors downloaded again. This is a hypothesis.
- 2024-11-27 has no NaN pixel. It has raw 4096 px maps. Its exclusion stays unexplained.
- The derived list has 974 days. The shipped file has the 971 days of the paper. `chasm prep dates` lists the three days as "only derived".
- The per-year counts in the email's table for 2019, 2022 and 2024 (266, 159, 329) match the shipped list, not the derived list.

**Unvalidated:**
- The 59.9 minute shift comes from the headers and the authors' list. We did not rerun their download.
- The earlier statement that the authors' 971 rule is "within 1 minute" holds only for the seven AIA maps. Their spread is at most 13 seconds on every day that the rule keeps.

## 4. The model files

`data/chasm_swpc_models/CHASM_SWPC_*_model.pt` are PyTorch zip archives. Each archive holds a **pickled whole `nn.Module`**, not a `state_dict`. The pickle references these classes: `src.MultiChannelCHDetection.chronnos.train.model.{CHRONNOS, FromImageModel, ToMaskModel, CoreModel, CombinedCoreModel, DownBlock, UpBlock, Conv2dBlock, ConvTranspose2dBlock}`. It also references standard `torch.nn` layers. The authors saved the models at `step=6`, `fade=False` (the final 512x512 model).

`chasm.train.compat.load_published_model` loads them through a restricted unpickler.
- The unpickler allows only those classes and an explicit list of `torch.nn`, `torch._utils`, `collections.OrderedDict` and `set` globals.
- Everything else raises `UnsafeModelError`.
- Tests show that the unpickler blocks seven gadget classes (`os.system`, `subprocess.*`, `eval`, `exec`, `getattr`, `open`).
- The ported model has 627 tensors and 67,438,225 parameters. All three published models load with `strict` matching.

We ran the published 1112 model on 10 test days. About 99.5% of the pixels agree with the provided predictions at threshold 0.5 (mean absolute difference 0.005). The 971 model agrees on only 95.7%. Section 11 gives the cause: the authors made its saved predictions with BatchNorm batch statistics (`train eval/predict --batch-stats`).

## 5. The input normalization

The Zenodo FITS files hold exposure-normalized **physical units**. AIA is in DN/s with small negative values. HMI is in gauss with both signs. The files are not normalized for the model. The model expects the CHRONNOS normalization at load time:
1. Clip to [0, vmax].
2. Apply the asinh stretch (`a = 0.005`).
3. Compute `x * 2 - 1`.

The per-channel vmax values are: AIA 94: 445.5, 131: 981.3, 171: 6457.5, 193: 7757.31, 211: 6539.8, 304: 3756, 335: 915. HMI 6173 uses a linear scale on [-100, 100]. `chasm.prep.sdo` implements this with numpy only. We checked it against astropy's `ImageNormalize` to 3e-8.

## 6. How the paper's statistics were (not) reproduced

### What the old code computes

- **The old training validation pass** (`chronnos/train/model.py`, `callback.py`, `metric.py`) is **not** the source of the paper's TSS.
  - After each epoch it runs in `model.eval()` on the November-December days (batch size 1, 512 px).
  - It computes the per-image IoU (smoothing 1e-6) and the per-image accuracy. The accuracy covers **only the hard-coded columns 160:351**. It averages over images.
  - The labels are the block-reduced masks thresholded at `>= 0.1`, with no flips.
  - It has no TSS, no full-disk variant and no threshold optimization.
- **The only TSS code in the old repo** is `CHASM/src/CHASM/stats/stats_helper.py`. `tables_from_raw_data.py` runs it.
  - For each day, it computes `pred > theta` and `gt > 0` over the **full 512x512 frame**. It counts TP, FP, FN and TN.
  - TSS = POD - FAR (0 if undefined). IoU = intersection / union (0 if the union is empty). It also computes the accuracy.
  - The table value is the **mean over days**. Days with no true positives count as 0.
  - It iterates over the whole predictions folder (all 1407 days) and filters by month.
  - Threshold optimization: it takes 200 percentiles of the flattened training predictions. The score is `(TSS + accuracy + IoU) / 3` on counts pooled over days. It then scores the best theta with the per-day mean.
  - The script passes `training_months=[11, 12]`. So it optimized on the test months. A TODO in the script doubts this.
  - It loads the truth masks raw, with no flip. The flip matters (section 2).
- **The paper** (Appendix B) says that the authors optimized the thresholds on the training split (January to October). It says that the "central band" is [-400", +400"]. The header-derived band (about columns 157 to 355 across the years) and the old hard-coded columns 160:351 give the same numbers within 0.0004.

### What `chasm train eval` reports

`--metrics pooled` (default): it sums the confusion counts over all days. It then computes accuracy, TSS and IoU.

`--metrics paper`: this is the way of the table script. It scores each day, sets undefined values to 0, and takes the mean over days. It uses 200 threshold candidates. The orientation change and the band options are as above.

### Results against the paper (1112 model, 194 test days, theta = 0.5, full disk)

| Variant | accuracy | TSS | IoU |
|---|---|---|---|
| Paper (Table 4) | .9740 | .7811 | .5413 |
| Pooled over days (default) | .9749 | .7653 | .5534 |
| Per-day mean, zero-filled (the table script) | .9749 | .7195 | .4966 |
| Per-day mean over the 177 days with TP > 0 | .9749 | .7888 | .5443 |
| Per-day mean, the 165 days of the 971 test set | .9752 | .7646 | .5223 |
| Pooled, the 165 days of the 971 test set | .9752 | .7991 | .5660 |

Other models at theta = 0.5 (194 days, per-day zero-filled, ours -> paper): 1407 .9701/.7054/.4693 -> .9687/.7597/.4985. 971 .9723/.6764/.4617 -> .9718/.7633/.5227.

Our optimized thresholds are about 0.89 (1112) and 0.88 (1407 and 971). The paper's thresholds are 0.9328, 0.9308 and 0.8976. The optimum is flat on the training days (score .9032 at 0.894 against .8999 at 0.9328). So small differences in the training day set move the optimum.

### Conclusions

1. Accuracy reproduces within 0.0014 everywhere. **TSS and IoU differ by 0.01 to 0.09**. The difference depends on how we combine days and which days we count. No tested variant reproduces both Tables 4 and 5. We tested pooled and per-day means, band and full disk, and flips. We also tested dilated and eroded labels, other day sets, other thresholds, and optimization on train or test days.
2. The paper's full-disk to band changes match **per-day** aggregation. But the absolute values sit about +.06 TSS and +.045 IoU above the per-day mean. It is as if about 16 days with TSS near 0 and IoU near 0 were absent from the average. Most of those days (12 of 17 with TP = 0) are the raw-193 A days of section 1. Section 13.4 tests this idea year by year. The evidence supports it. It does not prove it.
3. Not reproduced and unexplained:
   - The 192 against 194 test days.
   - The optimized thresholds.
   - The small accuracy offset.
   - The 1.5% disagreement of the 971 model with its saved predictions. This model needs `--batch-stats` (section 11).
4. Not tested: running the models in `train()` mode (it needs inference runs). Fractional (block-mean) masks as the authors originally used them, in place of the published binary masks.

### Reproducing the checks

```
uv run chasm train check --dataset 1112 -d data
uv run chasm train eval --predictions data/chasm_swpc_model_predictions/predictions/CHASM_1112_predictions \
    --dataset 1112 --split test --threshold 0.5 --allow-skipped
uv run chasm train eval --predictions ... --dataset 1112 --split test --metrics paper --allow-skipped
uv run chasm train eval --model data/chasm_swpc_models/CHASM_SWPC_1112_model.pt --dataset 1112 \
    --split test --limit 10 --compare-predictions data/chasm_swpc_model_predictions/predictions/CHASM_1112_predictions
```

For the exact flag spellings, run `uv run chasm train eval --help`.

## 7. Other facts that matter later

- **Regenerating masks from annotations** (`chasm prep masks`).
  - Disk detection with Hough circles finds 1,447 of 1,448 drawings. The one failure is a blank page.
  - Against the Zenodo masks, the mean IoU is 0.838 (median 0.870).
  - 40 days have a Zenodo mask that is about 28% smaller in area than ours. These include the worst ten days. This fits a circle about 15% larger in the original Hough step.
  - The rest is centre jitter of a few pixels. A best shift per day of up to 6 px would raise the mean to about 0.947.
  - The Zenodo masks remain the reference for training. Use regenerated masks for new annotations.
- **Drawings.** One drawing (`boul_neutl_fd_20220323_0721`) has EXIF orientation 6. The shared loader applies it. 39 annotated drawings have no Zenodo mask. This equals 1446 - 1407 (Table 1 of the paper).
- **The arXiv abstract page** still shows "1,111" dataset figures. Version 2 of the paper says 1,112.

## 8. Local training (M3): what we built and measured

`chasm train run` ports the old `Trainer`. It uses progressive stages from 8 to 512 px. Each resolution has a fade-in phase and then a fixed phase. Alpha ramps per batch. The optimizer is Adam(1e-3, betas 0/0.99, wd 1e-8). ExponentialLR 0.5 steps once per resolution. The loss is BCE with `norm = sum(y)/sum(1-y)` over the training labels of the stage. These facts are worth keeping:

- **Input order.** The old pipeline normalized at 512 px and block-averaged the normalized cube (`convertMaps`). It block-averaged the labels and thresholded them at 0.1 (`convertMasks`, `MaskDataset`). The dataset does the same, with the flipped label (section 2).
- **We reproduce and test the `add_param_group` quirk.** New fade-in blocks use the default learning rate of Adam (1e-3). They do not use the decayed rate. The stage learning rates were `[5e-4, 1e-3]` at 16 px, `[2.5e-4, 5e-4, 1e-3]` at 32 px and `[1.25e-4, 2.5e-4, 5e-4, 1e-3]` at 64 px (smoke run below). This is the default (`--legacy-param-group-lr`). `--decayed-param-group-lr` gives the new blocks the decayed rate.
- **The old code crashes with one epoch** (`np.diff` of a one-element ramp). The port does not.
- The loss weight `norm` shrinks with the resolution, because more of the frame is background. The values are 0.124 at 8 px, 0.093 at 16, 0.068 at 32 and 0.055 at 64 (16 days of 971).
- **Seed.** The code fixes no seed by default, as in the paper. It draws one and records it. A seeded run that resumes at a stage boundary ends with exactly the weights of an uninterrupted run (tested).
- **Schedule check against the paper.** The code uses the batch size `512 // res` and `min(100, 5120 // res)` epochs. This gives batch sizes 64, 32, 16, 8, 4, 2, 1 and epochs 100, 100, 100, 80, 40, 20, 10. This equals Table C2 of the paper.
  - Table C1 agrees on Adam (betas 0 and 0.99, weight decay 1e-8).
  - It agrees on the learning rate (1e-3, halved at each new resolution), the flips (p = 0.5 each) and the loss weight.
  - An earlier version of this document cited "Tables 12-13". The paper has no such tables.

### Smoke run (CPU, real data, 971 variant, outputs not in the repo)

Command: `train run --dataset 971 --limit 16 --max-resolution 64 --device cpu --seed 0`.
- The run used 16 train days (971 has no raw days, so 0 skipped), 7 stages and 66.9 M parameters. The total time was 2577 s (43 min).
- Wall time per stage (seconds per iteration):
  - 8 px fixed: 82 s (0.82).
  - 16 px: fade 258 s (2.6), fixed 280 s (2.8).
  - 32 px: fade 449 s (4.5), fixed 438 s (4.4).
  - 64 px: fade 531 s (3.3), fixed 526 s (3.3).
- The process used about 2.2 GB at its peak (measured on a short repeat). The cached data of 16 days is 70 MB.
- A stage checkpoint with optimizer state is 805 MB. `final_model.pt` is 268 MB.
- The mean training loss per epoch fell within every fixed stage:
  - 8 px: 0.159 -> 0.012.
  - 16 px: 0.097 -> 0.023.
  - 32 px: 0.098 -> 0.017.
  - 64 px: 0.013 -> 0.007.
- The loss jumps at the start of the last epochs of each fade-in. This is when the new, freshly initialized path takes over (alpha near 1).
- `train eval --model final_model.pt` on 3 test days at threshold 0.5 loads the checkpoint (modelKind `checkpoint`). It scores accuracy 0.953, TSS 0.27 and IoU 0.21 (full frame). The model has 16 days and 64 px. The result only proves that the checkpoint works.

### Cost estimate (not measured on a GPU)

We counted the convolution multiply-adds of the real network.
- One 512 px training iteration (batch 1) costs about 0.16 TFLOP (forward and backward). One 64 px iteration (batch 8) costs about 0.76 TFLOP.
- The whole paper schedule on the 918 train days of the 1112 variant costs about 53 PFLOP. The two 512 px stages cost 2.9 PFLOP of this.
- This CPU sustained about 0.23 TFLOP/s in the smoke run. So a full run would take about 60 h here.
- An A100 or A40 class GPU at an assumed 5 to 10 TFLOP/s effective fp32 would need about 1.5 to 3 h of arithmetic. The batch-1 512 px stages and the small stages use the GPU poorly. So a full run probably takes 3 to 8 GPU-hours. The 512 px stages alone probably take 0.3 to 0.8 h.
- This is an estimate from FLOP counts and the CPU measurement. It is not a GPU measurement. Measure a short GPU run before you commit.

### Remote run sizing (computed offline from the local files, not measured on a pod)

Command: `chasm train run --dataset 1112 --remote --dry-run` on the local `./data` (no `--extra-aia-dir`).
- The train split has 918 days. 807 days are usable. 111 days are raw 4096 px days that the run leaves out. So the remote run, like the local run, trains on 807 days unless you supply converted maps.
- The run needs 6456 map files (about 1.5 GiB, because the FITS files use compression) and 807 masks (about 404 MiB). This gives 2.05 GB in total, plus the day list.
- The model has 66.9 M parameters, whatever `--max-resolution` is. The wide early blocks dominate. So the 805 MB stage checkpoint and the 268 MB final model also hold for a 64 px smoke run.
- A run uses these parts of the volume: the data, 2 x 805 MB of checkpoints, 268 MB, 5 MB and a 150 MB margin. The old checkpoint stays until the run saves the new one, so two checkpoints count. The sum is about 4.1 GB for the full 1112 run and about 2.1 GB for the 16-day smoke run.
- The current 10 GB volume holds either run. The SAM checkpoint, the drawings and small files use 2.74 GB of it.

## 9. Facts from the original research folders (`D:\WPI\MQP`, `CHASM_2025/CHASM`)

This is a read-only check of the scripts and files of the authors. It settles some open points above.

| Question | What the original files show |
|---|---|
| Which days did the optimized threshold use? | `experiment2/threshold_search.py` loads the validation months `[11, 12]`. So it optimizes on the **test** months. The paper text says training months. |
| How does it score a threshold? | It pools the pixel counts over all days. It finds one best threshold **per metric** (TSS, accuracy, IoU, Dice). The candidates are percentiles of the pooled model outputs. The default of the script keeps outputs >= 0.5. The runs behind the result files used `min_threshold = 0.0` (so TSS peaks at 0.001). They used 200 candidates, or 1000 in a second run. |
| Result files | `CHASM1110_results.txt` (237 images): the best IoU is at 0.8766 (200 candidates) and 0.8933 (1000). The best accuracy is at 0.9594 and 0.9534. The best TSS is near 0.001. |
| Are the masks flipped? | Yes. Both `threshold_search.py` and `generate_csv_from_npy_folders.py` call `np.flipud` on the mask. |
| Central band | `filter_mask[:, 160:351]` in `generate_csv_from_npy_folders.py`. |
| How do the authors make the tables? | `generate_csv_from_npy_folders.py` writes one row of metrics per image. `create_table.py` keeps the Nov-Dec rows and takes the pandas mean (threshold 0.9 in the script). |
| Test days | The authors' own folders hold 194 Nov-Dec days for the "1111" model, 165 for "970" and 237 for 1407. No file gives 192. |
| 1111 against 1112 | The "1111" mask folder equals the 1112 date list minus 2017-01-24. The draft email `paper_review/dataset_count_correction_email.md` says that the tool flagged that day wrongly (`All Detected` = False, but the quality is Good). The email also says that "967" was a typo for 970, and that the right sizes are 1112 and 971. |
| Funnel | 1446 days annotated with the tool - 39 that miss a wavelength = 1407. 1407 - 295 removed by the quality filter = 1112. 1112 - 141 removed before the time shift = 971. |
| How did the authors make the AIA maps? | `aia_imagery.py` downloads from JSOC and runs `prepMap` (rotate, recenter, scale to 1.1 R_sun, cubic). It applies no exposure normalization and no degradation correction. This matches our finding that the files are plain DN. The code keeps the full-size file and writes a resampled copy. A day that nobody resampled would stay at 4096 px. This is a likely origin of the raw days. We did not prove it. |

Consequence for the paper: the threshold and test-day statements in the paper text do not match the scripts and folders of the authors. The scripts use the test months for the threshold. The folders hold 194 days.

## 10. Paper-style evaluation and `train predict` (measured December 2026)

New: `chasm train predict` saves one probability map per day. `chasm train eval --threshold search [--search-months 11,12] [--search-floor 0|0.5] [--candidates 200|1000] [--per-image-csv F] [--latex F]` reproduces the scripts of the authors (`threshold_search.py`, `generate_csv_from_npy_folders.py`, `create_table.py`, `csv_to_latex_table.py`). A test compares the search with a copy of the authors' code. All numbers below come from the provided Zenodo predictions, full frame, pooled counts.

**Our maps against the provided maps.** We ran `train predict --split test --limit 10 --device cpu`. Shape and dtype are identical (float32 512x512).
- 1112 model: 99.42% of the pixels lie on the same side of 0.5 (9 days. The tenth day is a raw day). The mean |diff| is 0.0059.
- 971 model: 95.67%. The mean |diff| is 0.042. The worst days reach 90%. The 2022 and 2024 days reach 97 to 99.5%. The 2017 and 2019 days reach 90 to 93%.

**Reproducing the result file of the authors exactly.** The file `CHASM1110_results.txt` comes from a run with `min_threshold = 0.0`, not 0.5. We used the provided 1112 predictions on the 237 days of the 1407 test split, months 11 and 12, floor 0 and 1000 candidates. We get the numbers of the authors digit for digit:
- IoU 0.5521 at 0.8933.
- Accuracy 0.9780 at 0.9534.
- TSS 0.8180 at 0.0009.
- Dice 0.7114.
- The same TP, FP, FN and TN (IoU: 1753612, 671811, 750980, 58951725).

At 200 candidates we get IoU 0.5519 at 0.8746 (authors: 0.5520 at 0.8766) and accuracy 0.9778 at 0.9374 (authors: 0.9779 at 0.9594). We cannot reproduce the 200-candidate file exactly, but we can reproduce the 1000-candidate file. So the 200-candidate run probably used slightly different outputs. The coarse grid is the reason why 200 and 1000 candidates give different optima. With floor 0, only a few candidates lie above 0.5.

**Optimal thresholds** (IoU = Dice optimum, 200 candidates, floor 0.5. The values for 1000 candidates are in brackets).

| Model | Search on Nov-Dec (authors' script) | Search on Jan-Oct (paper text) | Paper (Table 4) |
|---|---|---|---|
| 1112 (194 test, 918 train days) | 0.887 (0.886) | 0.942 (0.942) | 0.9328 |
| 1407 (237, 1170) | 0.880 | 0.933 (0.932) | 0.9308 |
| 971 (165, 806) | 0.915 | 0.937 (0.938) | 0.8976 |

With floor 0 and 200 candidates: 1112 gives 0.9135 (Nov-Dec) and 0.9459 (Jan-Oct). TSS alone peaks at the lowest thresholds (0.001) when the floor is 0. It peaks at 0.5 when the floor is 0.5. Accuracy peaks at 0.945 to 0.96.

**Does the gap close?** An earlier reading said: mostly yes, for the IoU or Dice optimum on the training months. Section 13.5 revises this reading.
- Our first search maximized mean(accuracy, TSS, IoU). It gave about 0.89. This is the objective that Appendix B of the paper states.
- The IoU optimum on Jan-Oct is 0.933 (1407, paper 0.9308) and 0.942 (1112, paper 0.9328).
- The optimum is flat. On the 1112 training days, the pooled IoU is 0.7999 at the paper's 0.9328 and 0.8009 at the optimum. For 1407 it is 0.7867 at both thresholds.
- For 971 the gap does not close: 0.937 against 0.8976. The IoU is 0.7772 at the paper's value and 0.7883 at the optimum. The 971 predictions are the ones that disagree with our model run.
- A search on the test months (as the authors' script does) gives 0.88 to 0.915. This is further from the paper than a search on the training months.
- Table B1 of the paper lists IoU-optimal thresholds of 0.9654 (1112), 0.9609 (1407) and 0.9443 (971). They differ from the thresholds of Table 4 and from our IoU optima. So the match of our IoU optima with Table 4 may be a coincidence (section 13.5).

**Per-image tables** (1112 provided predictions, 194 test days, threshold 0.887, the IoU optimum on Nov-Dec): mean IoU 0.520, accuracy 0.980, Dice 0.646, TSS 0.653. For the central band (columns 160:351) the values are 0.522, 0.965, 0.653 and 0.643. Dice has no value on days without a prediction and without a label. As in the authors' `create_table.py` (pandas `mean`), such days leave only the Dice mean.

**Memory.** `--search-floor 0` keeps every pixel of the searched days (about 5 bytes each, plus a sorted copy while it searches). The 1170 train days of the 1407 variant need several GB. The default floor 0.5 needs little.

## 11. Re-running the three published models on the converted data (December 2026)

Command: `chasm train eval --model data/chasm_swpc_models/CHASM_SWPC_<v>_model.pt --dataset <v> --extra-aia-dir processed_data/aia_fixed --threshold search --per-image-csv ... --latex ...`. We converted all 248 raw maps with `chasm prep sdo --raw`. So we score every test day (none skipped). The threshold is the IoU optimum over the training months (floor 0.5, so 0.5 is the lowest candidate). The files are `processed_data/results/eval_<v>.{txt,csv,tex}`.

**Protocol note.** Each model runs on its own test set here (165, 194 and 237 days). The paper runs all models on the 1112 test set (192 days, section 13.3). So the rows below do not compare directly with Tables 4 and 5.

| Model | Test days | Searched IoU threshold | Mean IoU (full) | Mean accuracy | Mean Dice | Mean TSS |
|---|---|---|---|---|---|---|
| 971, stored BatchNorm statistics | 165 | 0.5 (lowest candidate) | 0.188 | 0.965 | 0.285 | 0.224 |
| 971, `--batch-stats` | 165 | 0.9364 | 0.532 | 0.980 | 0.669 | 0.666 |
| 1112 | 194 | 0.9364 | 0.521 | 0.980 | 0.650 | 0.621 |
| 1407 | 237 | 0.8846 | 0.443 | 0.975 | 0.572 | 0.538 |

- The 1112 numbers agree with the provided predictions (section 10: IoU 0.520, accuracy 0.980).
- **The 971 model needs BatchNorm batch statistics (`--batch-stats`).**
  - With its stored running statistics, it scores far below the other two models (IoU 0.188).
  - With batch statistics, the model normalizes each day with its own statistics (BatchNorm in training mode, one day per batch, stored statistics untouched). The mean IoU is 0.481 at threshold 0.5 on the 165 test days. The authors' saved predictions give 0.498 on the same days. The stored-statistics run gives 0.188.
  - The pixel agreement with the saved predictions rises from 92 to 97% to 98 to 99% per day. On the first 8 test days it is 98.5% at one day per batch. Larger batches fit slightly worse.
  - The residual difference (mean |diff| 0.015, against 0.006 for 1112) is not explained.
  - The IoU search on the training months then gives 0.9364. The provided predictions gave 0.937. The paper lists 0.8976.
  - The 1112 and 1407 models do not need the flag. Their stored statistics reproduce their saved predictions to 99.4%.
  - The 971 test set (165 days) is not the 1112 test set (194 days). So the IoU of 971 does not compare with the IoU of 1112 row by row.
- The 1407 IoU optimum (0.8846) is lower than the paper's 0.9308. Section 10 found 0.933 on the provided predictions. The difference is the inputs. Here we score every day from the FITS maps, including the converted days.

## 12. State of the CLI, the Hub release and the open items (10 December 2026)

This section collects what we know now. The earlier sections keep the evidence.

### 12.1 The CLI

- **Stack.** Python 3.13, typer, rich and httpx. Mypy runs in strict mode. Ruff uses line length 100.
- **Command groups.** `gui`, `schema`, `zenodo`, `hf`, `sam`, `job`, `runpod`, `train`, `prep`, `swpc` and `sdo`. `chasm schema` prints every command, flag, data field and exit code as JSON. Use it as the command list.
- **Data rules.** Treat `./data` as read-only. Only `chasm zenodo download` and `chasm hf download` write to it. Every other command writes to `processed_data/`. A data guard enforces both rules. Dataset reads go through `chasm.data`.
- **Setup.** Run `uv sync --all-extras`. A plain `uv sync` or `uv run` rebuilds `.venv` without the extras. This happened in this session. Use `uv run --all-extras` for every command.
- **Windows folder case.** Git tracks the package as `src/chasm`. One Windows checkout had the folder `src/CHASM`. Python then failed with `No module named 'chasm'`. Renaming the folder to `src/chasm` fixed it.
- **Remote runs.** A remote run needs `--max-hours` and an approved worst-case price. The bootstrap script stops the job with `timeout -k 30`. It removes the pod when the job ends.
- **Tests.** The last full run before this session gave 1831 passed and 11 skipped. `tests/test_compute_bootstrap.py` now gives 40 passed and 1 skipped (a Windows-only skip).

**The exit-137 timeout path.** If a job ignores TERM, `timeout` sends KILL after 30 seconds. The shell then sees exit code 137, not 124. The bootstrap script reports 137 as a timeout only when two conditions hold. The job must have run at least `CHASM_TIMEOUT_SECONDS`, and the timeout detail must be set. Two tests cover this.
- One test uses a job that ignores TERM. It expects code 137 and the detail "timed out after ...".
- The other test uses a job that exits 137 at once. It expects "exited with code 137".
- The first test shortens the 30 second grace to 1 second in the rendered script. So it takes about 2 seconds.

### 12.2 The Hugging Face release

| Repo | Type | Content | Storage |
|---|---|---|---|
| `chopbeck/chasm-swpc` | dataset | six `.tar` archives, three date files, 45 Parquet shards, card | 26.0 GB |
| `chopbeck/chasm-swpc-971`, `-1112`, `-1407` | model | `model.safetensors`, `config.json`, card | 270 MB each |

- All four repos are private. Only the owner makes them public.
- The dataset uses six archives. The Hub rate-limits many small files.
- The account has 7 TB of storage, so the 26 GB release fits.
- The co-authors agreed on the licenses: CC BY-NC-SA 4.0 for the data and GPL-3.0 for the code and models.
- `tools/hf/cards.py` generates the four cards. They list the numbers of the paper only. They list no measured thresholds.
- The cards went to the Hub on 10 December 2026. We read them back from the Hub to check the content.
- The 971 card says to use `--batch-stats`. It gives the Table 4 values of the paper for 971: accuracy 0.9718, TSS 0.7633, IoU 0.5227.
- The package `chasm-2026` is not on PyPI (HTTP 404). The name `chasm` belongs to an unrelated project. The cards therefore install from GitHub: `pip install 'chasm-2026[hf,train] @ git+https://github.com/CBDevelopment/CHASM'`. We did not test this line against the repository.

### 12.3 Data checks made in this session

**NaN scan of the 3 days that only the derived 971 list contains.** Section 3a gives the result.

**File-size check of all 11,537 FITS files under `data/aia/`.** We compared each file size with the size that its header implies. No file is short. Astropy warns that some tile-compressed files may be truncated. These warnings are most likely false positives. The pixel data of those files reads without error.

### 12.4 Why the 971 model needs `--batch-stats`

Section 11 has the measurements. The stored BatchNorm statistics of the 971 model give a mean IoU of 0.188. Batch statistics give 0.481 at threshold 0.5. The authors' saved predictions give 0.498. We do not know the cause. One possible cause is that the stored running statistics do not match the training data. We did not test this.

A test would compare two sets of values for all three models. The first set holds the stored means and variances of each BatchNorm layer. The second set holds the statistics that we measure on the training days.

### 12.5 Open items

| # | Item | Status |
|---|---|---|
| 1 | The dataset card links to `CHASM-2026` | Done. The card links to `CHASM`. |
| 2 | 1407 threshold on converted inputs: 0.8846. Paper: 0.9308. | Open. Section 11 names the inputs as the difference. We did not prove the cause. |
| 3 | The 971 saved predictions differ from our `--batch-stats` run by about 1.5% of pixels. Paper threshold 0.8976, ours 0.936. | Open. |
| 4 | 3 derived-only 971 days, and 192 against 194 test days | Partly explained. 2 of the 3 days have NaN in the HMI map (section 3a). The 192 against 194 count differs only in 2024 (section 3). We have no explanation. |
| 5 | The NGDC and JSOC downloaders (`swpc` and `sdo`) | Open. We did not test them against the live services. |
| 6 | The exit-137 timeout path in `bootstrap.py` has no test | Done (12.1). |
| 7 | Storage for the 26 GB release | Done. The account has 7 TB. |
| 8 | The `cli-audit` script in `.claude/skills/cli-audit/` | Open. It targets JavaScript CLIs, so it reports false failures on this Python CLI. Use `chasm schema`. |

Other open points:
- The low IoU on converted raw-193 days (section 1).
- No full-size GPU training yet (section 8).
- The objective and the data of the paper's threshold search (section 13.5).
- The internal inconsistency between Tables B1 and 4 of the paper (section 13.5).

## 13. Cross-check of the paper's tables (10 December 2026)

We read version 2 of the paper (arXiv 2511.14044v2, text and page images). We compared each table that holds numbers we can test.

### 13.1 Tables we did not check

| Table | Why |
|---|---|
| 2 and 3 (bias correlations) | They need the per-day annotation flags and the CH areas. We did not recompute them. |
| A3 and A4 (CH area and count distributions) | Same reason. |
| D1 and D2 (finetuning) | We have no finetuned models. |
| Inter-annotator IoU (0.975 and 0.988) | The 160 overlapping annotations are not in the Zenodo release. |

### 13.2 Table 1 (dataset counts): reproduced

| Quantity | Paper (2017 / 2019 / 2022 / 2024 / total) | Ours |
|---|---|---|
| Annotations S0 | 359 / 365 / 359 / 363 / 1446 | Same |
| 1407 (S1) | 351 / 365 / 329 / 362 / 1407 | Same |
| Removed by quality filter Q | 105 / 98 / 72 / 32 / 307 | 102 / 98 / 63 / 32 / 295 |
| 1112 (S2) | 249 / 267 / 266 / 330 / 1112 | Same |
| 971 (S3) | 217 / 266 / 159 / 329 / 971 | Same as the shipped list |

The set Q in the paper also holds days that are in M (the days that miss a map). The difference is 3, 0, 9 and 0 days per year, which is 12 days in total. Our column counts the days that Q removes from S1 only. The note of Table 1 says that the sets overlap. So the 2022 row is consistent: 329 - 63 = 266. The set T (214 days) also holds days outside S2. This explains the 2022 value 266 - 107 = 159. The earlier remark "inconsistent arithmetic" was wrong.

### 13.3 Tables 4 and 5 are per-day means over 192 days

We multiplied each row of Table A1 by its number of days N (45, 43, 47, 57) and divided by 192. We did the same with Table A2.

| Model | Table A1, N-weighted (acc / TSS / IoU) | Table 4 at 0.5 | Table A2, N-weighted | Table 5 at 0.5 |
|---|---|---|---|---|
| 1112 | .9740 / .7811 / .5413 | .9740 / .7811 / .5413 | .9559 / .7604 / .5453 | .9559 / .7604 / .5453 |
| 1407 | .9687 / .7597 / .4985 | .9687 / .7597 / .4985 | .9459 / .7286 / .5027 | .9459 / .7286 / .5026 |
| 971 | .9718 / .7633 / .5227 | .9718 / .7633 / .5227 | .9524 / .7413 / .5262 | .9524 / .7414 / .5263 |
| SPoCA-CH | .9759 / .5626 / .4813 | .9759 / .5626 / .4813 | .9592 / .5869 / .5007 | .9592 / .5868 / .5007 |

All 24 values agree to the fourth decimal (to 0.0001 in the band table). An unweighted mean of the four years does not agree. For 1112 it gives TSS .7895. This proves three things:
1. Tables 4 and 5 are means of per-day values over the 192 test days.
2. The 971 and 1407 models ran on the same 192 days. The paper text says so.
3. The paper counts the days that have no true positive in N. The authors did not drop them from N.

Our 971 and 1407 results in sections 11 and 12 use 165 and 237 days. We need a run on the 192 days of the 1112 test set to compare with Table 4.

### 13.4 Per-year comparison for the 1112 model (theta 0.5)

We scored the provided 1112 predictions on the 194 test days. The values are per-day means (undefined values count as 0). We compared them with the 1112 rows of Tables A1 and A2. The days with zero true positives are the days where the predictions collapse.

| Year | Days (paper / ours) | TSS paper | TSS ours, all days | TSS ours, TP > 0 only | IoU paper | IoU ours, all days | IoU ours, TP > 0 only |
|---|---|---|---|---|---|---|---|
| 2017 | 45 / 45 | .8609 | .7306 | .8653 (38 days) | .6276 | .5281 | .6254 |
| 2019 | 43 / 43 | .8211 | .8252 | .8252 (43 days) | .6115 | .5976 | .5976 |
| 2022 | 47 / 47 | .8207 | .7303 | .8173 (42 days) | .5284 | .4821 | .5395 |
| 2024 | 57 / 59 | .6554 | .6253 | .6838 (54 days) | .4308 | .4105 | .4485 |

Findings:
- **2019 is the noise floor.** The test days of 2019 have no raw days and no zero-TP days. Our values still differ from the paper by 0.004 (TSS) and 0.014 (IoU). The band IoU differs by 0.018. So a difference of up to about 0.02 is not meaningful.
- **Counting the broken days as 0 does not reproduce 2017 or 2022.** The errors are 0.13 (2017) and 0.09 (2022).
- **The zero-TP days link to the raw files.** All 7 zero-TP days of 2017 are raw-193 days. 4 of the 5 zero-TP days of 2022 are raw-193 days. 1 of the 5 zero-TP days of 2024 is a raw-193 day (2024-11-27). The other zero-TP days (2022-12-10 and 2024-12-16, -17, -18 and -27) are not raw days.
- **Rules that remove the broken days fit the paper.** The largest absolute error over the five values (accuracy, full TSS, full IoU, band TSS, band IoU) is:

| Rule | 2017 | 2019 | 2022 | 2024 |
|---|---|---|---|---|
| Count every day, undefined = 0 | .132 | .018 | .093 | .030 |
| Leave out the raw-193 days | .005 (38 days) | .018 | .032 (43 days) | .019 (58 days) |
| Leave out the days with TP = 0 | .005 (38 days) | .018 | .015 (42 days) | .032 (54 days) |
| Leave out the days with any raw channel | .024 (29 days) | .018 | .015 (35 days) | .019 (58 days) |

- **No single rule is best.** The three leave-out rules fit 2017 and 2022 within about 0.03. We cannot tell them apart.
- **2024 does not fit.** No rule gets below 0.019. We tried all subsets of the zero-TP days. None reproduces the paper's .6554 and .4308 on 57 days.

What this means for the paper:
- Either the authors' predictions on the raw days were not broken, so those days scored like normal days. Or the authors' mean left out those days. Both give nearly the same mean. The data do not separate them.
- Because the paper counts 45 and 47 days for 2017 and 2022, the first reading is the simpler one. It supports the hypothesis in section 1: the authors used proper inputs for the tables.
- Our own conversion of the raw days does not remove the problem. The converted raw-193 days still score an IoU of about 0.24 (section 1). With our inputs, a 0.04 to 0.1 gap would remain in 2017 and 2022.
- The accuracy offset is small. Ours is +0.0018 (2022) and +0.0013 (2024) above the paper.

### 13.5 Thresholds (Appendix B, Tables 4, 5, B1 and B2)

What the paper states:
- It optimizes the average of accuracy, IoU and TSS.
- It searches up to 1,000 percentile candidates over the predictions of the training split (January to October).
- Table 5 uses its own thresholds for the central band: 0.9355 (1407), 0.9338 (1112) and 0.9000 (971). Table 4 uses 0.9308, 0.9328 and 0.8976.

What we found:
1. **The objective does not give the paper's values.** Our pooled search of the mean of the three metrics on the training months gives about 0.89 (1112) and about 0.88 (1407 and 971). The paper lists 0.93, 0.93 and 0.90. The optimum is flat. The score is .9032 at 0.894 and .8999 at 0.9328. So small changes in the data move it, but not by 0.04.
2. **The paper's optimization lowers the mean of the three metrics on the test set for the CHASM models.**

| Model | Mean of acc, TSS, IoU at 0.5 | Mean at the optimized threshold |
|---|---|---|
| CHASM-SWPC-1112 | .7655 | .7426 |
| CHASM-SWPC-1407 | .7423 | .7122 |
| CHASM-SWPC-971 | .7526 | .7384 |
| SPoCA-CH | .6733 | .7087 |

The values come from Table 4. For SPoCA-CH the optimization raises the mean. For the CHASM models it lowers the mean by 0.014 to 0.031. The paper says this itself: "TSS decreased for all CHASM-SWPC model metrics". A fall of this size is possible if the training and test sets differ. Our own 1112 model shows a fall of the same kind (see the run below). So this fall alone does not show a different objective.
3. **Table B1 contradicts Table 4.** A per-metric optimum cannot lie below a value at another threshold on the same data.

| Model | Table B1, best TSS | Table 4, TSS at 0.5 | Table B1, best IoU | Table 4, IoU at 0.9328 (1112), 0.9308 (1407), 0.8976 (971) |
|---|---|---|---|---|
| 1112 | .7793 | .7811 | .5479 | .5668 |
| 1407 | .7358 | .7597 | .5091 | .5316 |
| 971 | .8161 | .7633 | .5415 | .5495 |

For 1112 and 1407, the best TSS is below the TSS at 0.5. For all three CHASM models, the best IoU is below the IoU of Table 4. So Tables B1 and 4 cannot come from the same evaluation. We do not know which one differs.

The best-IoU thresholds of Table B1 are 0.9654, 0.9609 and 0.9443. They differ from the thresholds of Table 4. They also differ from our IoU optima on the training months (0.942, 0.933 and 0.937). The same holds for Table B2 and Table 5 (the central band).
4. **Consequence.** An earlier reading of section 10 said that the paper's thresholds fit an IoU search on the training months. The fit for 1112 and 1407 may be a coincidence. We now see no objective that gives the thresholds of Table 4 on our data.

**Run with the stated objective (10 December 2026).** We ran the published 1112 model on all 918 training days and on the 194 test days. The command was `chasm train eval --model data/chasm_swpc_models/CHASM_SWPC_1112_model.pt --dataset 1112 --extra-aia-dir processed_data/aia_fixed --threshold optimize --metrics paper`. This command maximizes the mean of accuracy, TSS and IoU. It scores each day and averages, as the table script does.

| Region | Threshold | Acc | TSS | IoU |
|---|---|---|---|---|
| Full disk, 0.5 | 0.5000 | .9743 | .7321 | .5076 |
| Full disk, optimized | 0.8884 | .9789 | .6611 | .5266 |
| Band, 0.5 | 0.5000 | .9550 | .7542 | .5400 |
| Band, optimized | 0.8807 | .9633 | .6976 | .5718 |

The values are per-day means over the 194 test days. Findings:
- The per-day objective also gives about 0.89, not the paper's 0.9328 (full disk) or 0.9338 (band). So the choice between pooled and per-day scoring does not explain the gap.
- Our model shows the same pattern as the paper. The optimized threshold raises accuracy and IoU, and it lowers TSS. The mean of the three metrics falls from .7380 to .7222. This fall (-0.016) is of the size that the paper shows (-0.023). So the fall in the paper's Table 4 is not evidence of a different objective. This weakens item 2 above.
- The optimized threshold on our data still differs from the paper's by about 0.04. We found no setting of the stated objective that gives the paper's thresholds.


### 13.6 Training setup (Appendix C): matches the code

Table C1 and Table C2 equal the defaults of `chasm train run` (section 8). We checked these items:
- The input channels and the 512 px resolution.
- The loss weight.
- Adam with betas 0 and 0.99 and weight decay 1e-8.
- The learning rate with its factor of 0.5 per stage.
- The flips with p = 0.5.
- The split, the batch sizes and the epochs per stage.

The paper trains on an NVIDIA A100 with no fixed seed. We have not trained at full size.

### 13.7 Smaller checks

- **Central band.** Table 5 and Table A2 state [-400", 400"]. This agrees with section 7. The header-derived band and the columns 160:351 differ by less than 0.0004.
- **Threshold values.** The paper's thresholds for the three CHASM models are the same in Table 4 and in our cards (0.8976, 0.9328 and 0.9308).
- **SPoCA-CH.** We have no SPoCA-CH predictions. We did not check its rows.
- **The counts in Table 1.** The count of non-unique CHs (1237, 1380, 1038 and 754 for 1112) agrees with section 4.2 of the paper. We did not recompute it from the annotation files.
