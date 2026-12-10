"""The machine contract: what every command's `--json` output looks like.

This is the single place the data fields, exit codes and next steps of each command are
defined, *before* the command code is written. Flags are not repeated here: `build_schema`
reads them from the live command tree, so they cannot drift from the real options.

Every `--json` run prints one document (see `chasm.ui.emit_json`):

    {"schemaVersion": 1, "command": "job status", "data": {...}, "nextSteps": ["..."]}

Rules: camelCase keys; times are ISO-8601 UTC strings (`2026-12-09T01:43:00Z`); numbers are
numbers; a negative verdict is data *and* a non-zero exit. Changing or removing a field
bumps `SCHEMA_VERSION`; adding one does not. `chasm schema` prints all of this, and
tests/test_json_contract.py checks real output against it.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, get_args, get_origin

SCHEMA_VERSION = 1

Fields = tuple["Field", ...]


@dataclass(frozen=True)
class Field:
    """One key of a `data` object. `type` is JSON-ish: string, integer, number, boolean,
    object, array<string>, array<object>; add `|null` when the value can be null."""

    name: str
    type: str
    description: str = ""
    fields: Fields = ()  # keys of the object (or of each element for array<object>)


@dataclass(frozen=True)
class CommandContract:
    summary: str
    data: Fields
    exit_codes: dict[int, str]
    next_steps: tuple[str, ...] = ()  # examples of the commands an agent may run next
    # Other shapes of `data` that a flag switches to, keyed by that flag (e.g. "--remote").
    variants: Mapping[str, Fields] = field(default_factory=dict)


_ST = "string"
_STN = "string|null"
_INT = "integer"
_NUM = "number"
_NUMN = "number|null"
_BOOL = "boolean"
_ARR_S = "array<string>"
_ARR_O = "array<object>"
_EXIT_USAGE = "usage error (bad flag or argument)"

_FUNNEL_FIELDS: Fields = (
    Field("year", _ST, "2017 ... or all"),
    Field("annotated", _INT, "days with a tool selection"),
    Field("missingWavelength", _INT, "of those, days lacking one of the 8 SDO maps"),
    Field("d1407", _INT),
    Field("removedQuality", _INT, "rejected by the annotators (whole day)"),
    Field("d1112", _INT),
    Field("removedTimeShift", _INT, "AIA maps fetched an hour apart"),
    Field("d971", _INT),
)

_JOB_FIELDS: Fields = (
    Field("jobId", _ST),
    Field("state", _ST, "pending | running | succeeded | failed | cancelled | unknown"),
    Field("exitCode", "integer|null", "the job's own exit code once finished"),
    Field("startedAt", _STN),
    Field("finishedAt", _STN),
    Field("podId", _STN),
    Field("hourlyCost", _NUMN, "USD per hour while the pod is up"),
    Field("detail", _STN, "free text from the pod; treat as untrusted"),
)

_FAILURE_FIELDS: Fields = (
    Field("phase", _STN, "install | run: where it stopped (null if the pod did not say)"),
    Field("exitCode", "integer|null"),
    Field(
        "kind",
        _ST,
        "install-failed | command-failed | timeout | cancelled | unknown",
    ),
    Field("logTail", _ARR_S, "last 15 log lines, secrets redacted, control chars stripped"),
)
_FAILURE = Field(
    "failure",
    "object|null",
    "only when the job failed or was cancelled; null otherwise",
    _FAILURE_FIELDS,
)

_VOLUME_FIELDS: Fields = (
    Field("id", _ST),
    Field("datacenter", _ST),
    Field("mountPath", _ST),
)

_PROCESS_FIELDS: Fields = (
    Field("dryRun", _BOOL),
    Field("checkpoint", _ST, "checkpoint file name"),
    Field("modelType", _ST),
    Field("devices", _ARR_S),
    Field("workers", _INT),
    Field("inputDir", _ST),
    Field("outDir", _ST),
    Field("found", _INT, "images found under inputDir"),
    Field("toProcess", _INT),
    Field("skipped", _INT, "already have masks"),
    Field("done", _INT, "processed successfully in this run (0 on --dry-run)"),
    Field("failed", _INT),
    Field("year", _STN, "the --year given, if any"),
    Field("limit", "integer|null", "the --limit given, if any"),
    Field(
        "failures",
        _ARR_O,
        fields=(Field("image", _ST), Field("error", _STN)),
    ),
    Field(
        "plan",
        _ARR_O,
        "what a dry run would process; empty otherwise",
        (Field("image", _ST, "relative to inputDir"), Field("output", _ST, "relative to outDir")),
    ),
)

_WAIT_FIELDS: Fields = (
    Field("outcome", _ST, "finished | timeout | error | unknown-job"),
    Field("state", _ST, "last state seen"),
    Field("exitCode", "integer|null", "the job's own exit code once finished"),
    Field("timedOut", _BOOL, "the wait ended while the job was still running"),
    Field("waitedSeconds", _NUM),
    _FAILURE,
)

_SUBMIT_FIELDS: Fields = (
    Field("dryRun", _BOOL),
    Field("launched", _BOOL),
    Field("jobId", _STN, "null on --dry-run"),
    Field("podId", _STN, "null on --dry-run"),
    Field("command", _ARR_S),
    Field("gpuTypes", _ARR_S, "in order of preference"),
    Field("gpuCount", _INT),
    Field("cloud", _ST),
    Field("volume", "object", fields=_VOLUME_FIELDS),
    Field("maxHours", _NUMN),
    Field(
        "pricePerHour",
        "object",
        "USD per hour across the GPU types listed; null when the catalog has no price",
        (Field("min", _NUMN), Field("max", _NUMN)),
    ),
    Field("worstCaseCost", _NUMN, "max price x maxHours; null with no cap or no price"),
    Field("hourlyCost", _NUMN, "the launched pod's real rate; null on --dry-run"),
    Field("wait", "object|null", "only with --wait: how the wait ended", _WAIT_FIELDS),
)

_WHEEL_FIELDS: Fields = (
    Field("wheel", _ST, "wheel file name"),
    Field("sizeBytes", _INT),
    Field("sha8", _ST, "first 8 hex digits of the wheel's sha256"),
    Field("key", _ST, "object key on the volume"),
    Field("status", _ST, "dry-run | uploaded | skipped | pending (not shipped yet)"),
    Field("requirement", _ST, "pip requirement that installs it on a pod"),
)

_REMOTE_SAM_FIELDS: Fields = (
    *_SUBMIT_FIELDS,
    Field("year", _ST),
    Field("modelType", _ST, "vit_h | vit_l | vit_b"),
    Field("limit", "integer|null"),
    Field(
        "uploads",
        "object",
        "the year's drawings that are copied to the volume before launch (none on --dry-run)",
        (
            Field("source", _ST),
            Field("destination", _ST, "folder on the volume"),
            Field("files", _INT),
            Field("sizeBytes", _INT),
        ),
    ),
    Field("wheel", "object", "chasm itself, shipped to the volume", _WHEEL_FIELDS),
)

_REMOTE_TRAIN_FIELDS: Fields = (
    *_SUBMIT_FIELDS,
    Field("dataset", _ST),
    Field("maxResolution", _INT),
    Field("seed", "integer|null"),
    Field("limit", "integer|null"),
    Field(
        "priceSource",
        _ST,
        "live-catalog (real launch) | offline-table (--dry-run: conservative, not a quote)",
    ),
    Field(
        "days",
        "object",
        "the train-split days the run uses",
        (
            Field("candidates", _INT),
            Field("used", _INT),
            Field("skipped", _INT),
            Field("skippedByReason", "object", "raw | missing | unreadable -> count"),
        ),
    ),
    Field(
        "stages",
        _ARR_O,
        "the schedule",
        (
            Field("index", _INT),
            Field("resolution", _INT),
            Field("fade", _BOOL),
            Field("batch", _INT),
            Field("epochs", _INT),
            Field("iterations", _INT),
        ),
    ),
    Field(
        "upload",
        "object",
        "the files the run needs on the volume, and how many of them it already has",
        (
            Field("files", _INT, "all files of the plan"),
            Field("sizeBytes", _INT),
            Field("toUploadFiles", _INT, "not on the volume yet (all of them on --dry-run)"),
            Field("toUploadBytes", _INT),
            Field("alreadyThereFiles", _INT, "same key and size on the volume: skipped"),
            Field("alreadyThereBytes", _INT),
            Field("byKind", "object", "kind (fits, extra-fits, mask, days) -> bytes"),
            Field("extraOverlay", _BOOL, "some maps come from an --extra-aia-dir"),
            Field("daysFile", _ST, "the day list on the volume"),
        ),
    ),
    Field(
        "volumeFit",
        "object",
        "will the run fit on the volume; chasm never resizes or deletes anything",
        (
            Field("measured", _BOOL, "false on --dry-run: size and contents are assumptions"),
            Field("capacityBytes", "integer|null"),
            Field("usedBytes", _INT),
            Field("freeBytes", "integer|null"),
            Field("neededBytes", _INT, "upload + run + margin"),
            Field("uploadBytes", _INT),
            Field("runBytes", _INT, "checkpoints and the final model"),
            Field("marginBytes", _INT),
            Field("fits", _BOOL),
        ),
    ),
    Field(
        "estimate",
        "object",
        "rough cost of the whole schedule (from FLOP counts, not a GPU measurement)",
        (
            Field("gpuHours", "array<number>", "[low, high]; empty for a shortened run"),
            Field("cost", "array<number>", "[low, high] USD at the quoted price; empty likewise"),
            Field("note", _ST),
        ),
    ),
    Field(
        "wheel", "object|null", "chasm itself; null on --dry-run (nothing is built)", _WHEEL_FIELDS
    ),
)

CONTRACT: dict[str, CommandContract] = {
    "sam list": CommandContract(
        "List the SAM checkpoints with sizes and a recommendation.",
        (
            Field("baseUrl", _ST),
            Field(
                "checkpoints",
                _ARR_O,
                fields=(
                    Field("key", _ST, "short name for `sam download`, e.g. vit_b"),
                    Field("filename", _ST),
                    Field("description", _ST),
                    Field("sizeBytes", "integer|null"),
                    Field("recommendation", _STN),
                ),
            ),
        ),
        {0: "listed", 1: "failed"},
        ("chasm sam download vit_b",),
    ),
    "sam download": CommandContract(
        "Download a SAM checkpoint (resumes; skips a complete file).",
        (
            Field("key", _ST),
            Field("filename", _ST),
            Field("path", _ST),
            Field("sizeBytes", _INT),
            Field("status", _ST, "downloaded | skipped"),
        ),
        {0: "downloaded or already present", 1: "failed", 2: _EXIT_USAGE},
        ("chasm sam process-swpc data/drawings -c vit_b",),
    ),
    "sam process-swpc": CommandContract(
        "Generate SAM masks for a directory of drawings (runs locally).",
        _PROCESS_FIELDS,
        {0: "ok", 1: "one or more images failed, or a setup error", 2: _EXIT_USAGE},
        ("chasm sam process-swpc data/drawings -o processed_data/sam_masks",),
        {"--remote": _REMOTE_SAM_FIELDS},
    ),
    "sam import": CommandContract(
        "Fetch a remote SAM job's masks into processed_data/sam_masks/<year>/, "
        "validating every file.",
        (
            Field("jobId", _ST),
            Field("dest", _ST, "absolute path of the destination folder"),
            Field("year", _STN),
            Field("found", _INT, "mask files in the job's outputs (for --year)"),
            Field("otherYears", _INT, "mask files skipped because they are for another year"),
            Field("masks", _INT, "masks inside the valid files"),
            Field("imported", _INT, "new files written to dest"),
            Field("unchanged", _INT, "identical file already in dest"),
            Field("replaced", _INT, "different file overwritten (--force)"),
            Field("conflicts", _ARR_S, "different file kept in dest; re-run with --force"),
            Field(
                "unreadable",
                _ARR_O,
                "files that failed validation and were not imported",
                (Field("file", _ST), Field("error", _ST, "control characters stripped")),
            ),
            Field(
                "missingOutputs",
                "array<string>|null",
                "local drawings with no mask file; null when no local drawings folder",
            ),
        ),
        {
            0: "all mask files imported or already present",
            1: "unreadable or conflicting files, no mask files found, or the job could not be read",
            2: "unknown job or bad argument",
        },
        ("chasm gui --sam-masks processed_data/sam_masks",),
    ),
    "hf list": CommandContract(
        "List the groups of files in the Hugging Face dataset repo.",
        (
            Field("repo", _ST),
            Field(
                "groups",
                _ARR_O,
                fields=(
                    Field("name", _ST),
                    Field("files", _INT),
                    Field("sizeBytes", _INT),
                ),
            ),
            Field("totalBytes", _INT),
        ),
        {0: "listed", 1: "the Hub could not be reached or the repo is missing"},
        ("chasm hf download --only aia --dry-run",),
    ),
    "hf download": CommandContract(
        "Download the dataset and models from Hugging Face (resumable, same layout as Zenodo).",
        (
            Field("repo", _ST),
            Field("revision", _STN, "null for the default branch"),
            Field("outDir", _ST),
            Field("dryRun", _BOOL),
            Field("groups", _ARR_S),
            Field("totalFiles", _INT),
            Field("pendingFiles", _INT, "files that were (or, on --dry-run, would be) downloaded"),
            Field("pendingBytes", _INT),
            Field("failed", _ARR_S, "files still missing or the wrong size afterwards"),
        ),
        {
            0: "ok",
            1: "a file is missing, the Hub failed, or `hf` extra not installed",
            2: _EXIT_USAGE,
        },
        ("chasm hf list",),
    ),
    "zenodo list": CommandContract(
        "List the files in a Zenodo record.",
        (
            Field("recordId", _ST),
            Field("title", _ST),
            Field(
                "files",
                _ARR_O,
                fields=(
                    Field("name", _ST),
                    Field("sizeBytes", _INT),
                    Field("checksum", _ST),
                ),
            ),
            Field("totalBytes", _INT),
        ),
        {0: "listed", 1: "failed"},
        ("chasm zenodo download README.md",),
    ),
    "zenodo download": CommandContract(
        "Download files from a Zenodo record (checksum-verified, resumable).",
        (
            Field("recordId", _ST),
            Field("outDir", _ST),
            Field("dryRun", _BOOL),
            Field(
                "pending",
                _ARR_O,
                "files that were (or, on --dry-run, would be) downloaded",
                (Field("name", _ST), Field("sizeBytes", _INT)),
            ),
            Field("downloaded", _ARR_S),
            Field("skipped", _ARR_S, "already present"),
            Field("extracted", _ARR_S),
            Field("failed", _ARR_S),
        ),
        {0: "ok", 1: "one or more files failed, or a setup error", 2: _EXIT_USAGE},
        ("chasm zenodo list",),
    ),
    "train list": CommandContract(
        "List the CHASM-SWPC dataset variants: day counts, train/test split and file coverage.",
        (
            Field("dataDir", _ST),
            Field(
                "datasets",
                _ARR_O,
                "one per variant (971, 1112, 1407)",
                (
                    Field("name", _ST),
                    Field("available", _BOOL, "its dates file exists and parses"),
                    Field("days", _INT),
                    Field(
                        "perYear",
                        _ARR_O,
                        fields=(Field("year", _INT), Field("days", _INT)),
                    ),
                    Field("trainDays", _INT, "January to October"),
                    Field("testDays", _INT, "November and December"),
                    Field(
                        "testPerYear",
                        _ARR_O,
                        fields=(Field("year", _INT), Field("days", _INT)),
                    ),
                    Field("complete", _INT, "days with all 8 FITS files and the mask"),
                    Field("incomplete", _INT, "days missing at least one file"),
                    Field("error", _STN, "why the dates file could not be used"),
                ),
            ),
        ),
        {0: "listed (also when a dates file is missing: see error)", 2: _EXIT_USAGE},
        ("chasm train check --dataset 1112",),
    ),
    "train check": CommandContract(
        "Verify that every file a dataset variant needs exists (8 FITS maps and the mask per day).",
        (
            Field("dataset", _ST),
            Field("dataDir", _ST),
            Field("days", _INT),
            Field("complete", _INT, "days with every file present"),
            Field("ok", _BOOL, "no day is missing anything"),
            Field("missingFits", _INT, "FITS files missing in total"),
            Field("missingMasks", _INT, "masks missing in total"),
            Field(
                "missing",
                _ARR_O,
                "the first days that lack something (at most `limit`)",
                (
                    Field("date", _ST),
                    Field("wavelengths", "array<number>", "wavelengths with no FITS file"),
                    Field("mask", _BOOL, "the mask file is missing"),
                ),
            ),
        ),
        {0: "complete", 1: "something is missing, or the dates file is unusable", 2: _EXIT_USAGE},
        ("chasm train list",),
    ),
    "train eval": CommandContract(
        "Score a CHASM-SWPC model (or saved predictions) on a dataset's test or train days: "
        "accuracy, TSS and IoU on the full frame and the central band.",
        (
            Field("dataset", _ST),
            Field("dataDir", _ST),
            Field("split", _ST, "test (November-December) | train (January-October)"),
            Field(
                "source",
                "object",
                "where the probabilities come from",
                (
                    Field("kind", _ST, "model | predictions"),
                    Field("path", _ST),
                    Field("device", _STN, "null for saved predictions"),
                    Field(
                        "modelKind",
                        _STN,
                        "checkpoint (chasm train run) | published | safetensors; null if none",
                    ),
                ),
            ),
            Field("band", _ST, "header (+-400 arcsec from RSUN_OBS) | fixed (old columns 160:351)"),
            Field("zeroOutsideDisk", _BOOL, "probabilities beyond one solar radius set to 0"),
            Field("requestedDays", _INT, "days in the split (after --limit)"),
            Field("evaluatedDays", _INT),
            Field(
                "skipped",
                _ARR_O,
                "days that could not be read (e.g. a raw 4096 px map); not scored",
                (Field("date", _ST), Field("reason", _ST, "control characters stripped")),
            ),
            Field("metrics", _ST, "pooled | paper: which averaging fills accuracy, tss, iou"),
            Field("thresholdMode", _ST, "fixed | optimize | search"),
            Field(
                "optimization",
                "object|null",
                "only with --threshold optimize: the search on the train split",
                (
                    Field("trainDays", _INT, "days of the train split searched"),
                    Field("skippedDays", _INT, "train days that could not be read"),
                    Field("candidates", "object", "percentile candidates tried per region"),
                ),
            ),
            Field(
                "search",
                "object|null",
                "only with --threshold search: the authors' per-metric threshold search "
                "(pooled pixel counts, candidates are percentiles of the outputs >= 0.5)",
                (
                    Field("months", "array<number>", "calendar months the search used"),
                    Field("days", _INT, "days searched (after --limit)"),
                    Field("skippedDays", _INT, "searched days that could not be read"),
                    Field("candidates", _INT, "candidates requested (--candidates)"),
                    Field("floor", _NUM, "only outputs >= floor make candidates (--search-floor)"),
                    Field(
                        "regions",
                        "object",
                        "full | band -> {candidates, metrics}; metrics maps tss | accuracy | "
                        "iou | dice -> {threshold, score, tp, fp, fn, tn}",
                    ),
                ),
            ),
            Field(
                "perImage",
                "object|null",
                "only with --per-image-csv: one row per scored day written to csv",
                (
                    Field("csv", _ST, "path written"),
                    Field(
                        "threshold", _NUM, "the threshold of the rows (strict >, as the authors)"
                    ),
                    Field("thresholdKind", _ST, "fixed | optimized | searched-iou"),
                    Field("bandColumns", _ST, "e.g. 160:351"),
                    Field("rows", _INT),
                    Field("summaryMonths", "array<number>", "months averaged in the summary"),
                    Field("summaryDays", _INT, "rows in those months"),
                    Field(
                        "summary",
                        "object",
                        "full | band -> mean iou, accuracy, dice, tss over the summary rows",
                    ),
                    Field("latex", _STN, "path of the LaTeX table when --latex was given"),
                ),
            ),
            Field(
                "results",
                _ARR_O,
                "one row per region and threshold; pooled = counts summed over days, "
                "perDay = the metric of each day averaged",
                (
                    Field("region", _ST, "full | band"),
                    Field(
                        "thresholdKind",
                        _ST,
                        "fixed | optimized | search-<metric> (tss, accuracy, iou, dice)",
                    ),
                    Field("threshold", _NUM),
                    Field("accuracy", _NUMN),
                    Field("tss", _NUMN, "sensitivity + specificity - 1"),
                    Field("iou", _NUMN),
                    Field("pooled", "object", "accuracy, tss, iou of the counts summed over days"),
                    Field("perDay", "object", "accuracy, tss, iou averaged over days"),
                    Field(
                        "perDayZeroFilled",
                        "object",
                        "perDay, but an undefined sensitivity or IoU counts as 0",
                    ),
                    Field("counts", "object", "tp, fp, fn, tn summed over days"),
                ),
            ),
            Field(
                "comparison",
                "object|null",
                "only with --compare-predictions: model probabilities vs the saved ones",
                (
                    Field("days", _INT),
                    Field("threshold", _NUM, "the threshold of the first full-frame row"),
                    Field("maxAbsDiff", _NUMN),
                    Field("worstDay", _STN),
                    Field("meanAbsDiff", _NUMN, "mean over days of the per-day mean"),
                    Field("agreement", _NUMN, "fraction of pixels on the same side of threshold"),
                ),
            ),
            Field(
                "cubes",
                "object",
                "input cubes read: fromCache (processed_data/train_inputs/cubes) and fromFits",
            ),
            Field("ok", _BOOL, "every requested day was scored"),
        ),
        {
            0: "scored every requested day (or skipped ones were allowed with --allow-skipped)",
            1: "failed: no day could be scored, a day was skipped, or the model/dependencies "
            "could not be loaded",
            2: _EXIT_USAGE,
        },
        ("chasm train eval --model data/chasm_swpc_models/CHASM_SWPC_1112_model.pt --limit 10",),
    ),
    "train predict": CommandContract(
        "Run a CHASM-SWPC model on a dataset's days and save one probability map per day "
        "(<out>/<YYYY-MM-DD>.npy, float32, 512x512, the orientation of the FITS maps, the format "
        "of the published predictions) so `train eval --predictions` scores them.",
        (
            Field("dryRun", _BOOL, "true: nothing was loaded or written"),
            Field("dataset", _ST),
            Field("dataDir", _ST),
            Field("split", _ST, "test | train | all"),
            Field("datesFile", _STN, "the --dates file that replaced the dataset's list"),
            Field("outDir", _ST),
            Field(
                "model",
                "object",
                "the model that makes the maps",
                (
                    Field("path", _ST),
                    Field("device", _STN, "null on a dry run"),
                    Field(
                        "modelKind", _STN, "checkpoint | published | safetensors; null on a dry run"
                    ),
                ),
            ),
            Field("batchSize", _INT),
            Field("force", _BOOL, "existing maps are recomputed"),
            Field("requestedDays", _INT, "days in the split (after --limit)"),
            Field("usedDays", _INT, "days whose inputs are usable (to write or already there)"),
            Field("toWrite", _INT, "days that need a map (all usable days with --force)"),
            Field("written", _INT, "maps written in this run (0 on --dry-run)"),
            Field("existing", _INT, "usable days whose map already existed and was kept"),
            Field(
                "skipped",
                _ARR_O,
                "days without usable inputs (e.g. a raw 4096 px map); no map is written",
                (
                    Field("date", _ST),
                    Field("reason", _ST, "raw | missing | unreadable"),
                    Field("detail", _ST, "control characters stripped"),
                ),
            ),
            Field(
                "failed",
                _ARR_O,
                "days whose inputs looked usable but could not be read or predicted",
                (Field("date", _ST), Field("error", _ST, "control characters stripped")),
            ),
            Field("seconds", _NUMN, "wall time of the run; null on a dry run"),
            Field("cubes", "object", "input cubes read: fromCache and fromFits"),
            Field("ok", _BOOL, "no day was skipped or failed"),
        ),
        {
            0: "all usable days predicted (or a dry run planned); with skipped days only "
            "with --allow-skipped",
            1: "days were skipped or failed (no --allow-skipped), no day could be predicted, "
            "the model could not be loaded, or dependencies are missing",
            2: _EXIT_USAGE,
        },
        ("chasm train eval --predictions OUT --dataset 1112",),
    ),
    "train run": CommandContract(
        "Train CHASM-SWPC locally: progressive growing 8 -> 512 px on the dataset's train split "
        "(January-October), a checkpoint after every stage, final_model.pt and run.json in --out. "
        "--dry-run only shows the stage table, the day counts and the estimated memory.",
        (
            Field("dryRun", _BOOL, "true: nothing was read in full or written"),
            Field("dataset", _ST),
            Field("dataDir", _ST),
            Field("outDir", _ST),
            Field("device", _STN, "null on a dry run"),
            Field("maxResolution", _INT),
            Field("seed", "integer|null", "the seed used (drawn and recorded when none was given)"),
            Field("seedFixed", _BOOL, "a --seed was given (the paper's runs had none)"),
            Field("legacyParamGroupLr", _BOOL, "new fade-in blocks start at the undecayed lr"),
            Field(
                "days",
                "object",
                "train-split days: candidates, used, skipped by reason",
                (
                    Field("candidates", _INT, "train-split days considered (after --limit)"),
                    Field("used", _INT),
                    Field("skipped", _INT),
                    Field("skippedByReason", "object", "raw | missing | unreadable -> count"),
                    Field(
                        "skippedDays",
                        _ARR_O,
                        "every skipped day",
                        (Field("date", _ST), Field("reason", _ST), Field("detail", _ST)),
                    ),
                ),
            ),
            Field(
                "stages",
                _ARR_O,
                "the schedule; seconds and lastLoss are null on a dry run",
                (
                    Field("index", _INT),
                    Field("resolution", _INT),
                    Field("fade", _BOOL, "fade-in stage (false: fixed)"),
                    Field("batch", _INT),
                    Field("epochs", _INT),
                    Field("iterations", _INT, "optimizer steps in the stage"),
                    Field("seconds", _NUMN),
                    Field("lastLoss", _NUMN, "mean training loss of the last epoch"),
                ),
            ),
            Field("estimatedMemoryBytes", _INT, "RAM of the cached cubes and labels"),
            Field("resumedFromStage", "integer|null"),
            Field("seconds", _NUMN, "wall time of the run"),
            Field("finalModel", _STN, "path of final_model.pt"),
            Field("runFile", _STN, "path of run.json"),
            Field("cubes", "object", "input cubes read: fromCache and fromFits"),
            Field("ok", _BOOL),
        ),
        {
            0: "trained (or a dry run planned) successfully; with --remote: launched",
            1: "failed: no usable day, NaN loss, existing run without --resume, missing "
            "dependencies; with --remote also: the run does not fit on the volume, the "
            "killswitch is on, or (--wait) the job failed",
            2: _EXIT_USAGE,
        },
        (
            "chasm train eval --model OUT/final_model.pt --dataset 1112",
            "chasm train run --dataset 971 --out OUT --resume",
        ),
        {"--remote": _REMOTE_TRAIN_FIELDS},
    ),
    "train import": CommandContract(
        "Bring a finished remote training run home: final_model.pt, run.json, history.json and "
        "done.json go to --out after the files are checked (hash, loads, parameters match).",
        (
            Field("jobId", _ST),
            Field("dest", _ST, "absolute path of the destination folder"),
            Field("ok", _BOOL, "validated and installed (or already there)"),
            Field("problems", _ARR_S, "why nothing was imported; control characters stripped"),
            Field("dataset", _STN),
            Field(
                "finalModel",
                "object|null",
                "the validated model",
                (
                    Field("path", _ST),
                    Field("sizeBytes", _INT),
                    Field("sha256", _ST),
                    Field("parameters", _INT),
                ),
            ),
            Field("maxResolution", "integer|null"),
            Field("stages", "integer|null"),
            Field("days", "integer|null", "training days recorded in run.json"),
            Field("seed", "integer|null"),
            Field("seedFixed", "boolean|null"),
            Field("seconds", _NUMN, "training wall time the pod recorded"),
            Field("written", _ARR_S, "new files in dest"),
            Field("unchanged", _ARR_S, "identical file already in dest"),
            Field("replaced", _ARR_S, "different file overwritten (--force)"),
            Field("conflicts", _ARR_S, "different file kept in dest; re-run with --force"),
        ),
        {
            0: "validated and installed (or already identical)",
            1: "the job did not succeed, its files are missing/corrupt/mismatched (nothing is "
            "written), or a different file is in --out (use --force)",
            2: "unknown job or bad argument",
        },
        ("chasm train eval --model OUT/final_model.pt --dataset 1112",),
    ),
    "prep masks": CommandContract(
        "Turn tool selections on SWPC drawings into whole-disk training masks (YYYY-MM-DD.npy).",
        (
            Field("dryRun", _BOOL),
            Field("drawingsDir", _ST),
            Field("selectionsDir", _ST),
            Field("outDir", _ST),
            Field("zenodoLayout", _BOOL, "(512, 512, 1) int16 instead of (512, 512) uint8"),
            Field("includeFlagged", _BOOL),
            Field("found", _INT, "days with a drawing (after --year/--dates)"),
            Field("toProcess", _INT),
            Field("skipped", _INT, "output already exists (use --force)"),
            Field("unannotated", _INT, "days with a drawing but no annotation file"),
            Field(
                "duplicateDates",
                _ARR_O,
                "days with more than one drawing: the earliest annotated one is used",
                (Field("date", _ST), Field("drawings", _ARR_S)),
            ),
            Field("done", _INT, "written in this run (0 on --dry-run)"),
            Field("failed", _INT),
            Field("limit", "integer|null"),
            Field("failures", _ARR_O, fields=(Field("date", _ST), Field("error", _STN))),
            Field(
                "plan",
                _ARR_O,
                "what a dry run would write; empty otherwise",
                (Field("date", _ST), Field("drawing", _ST), Field("output", _ST)),
            ),
        ),
        {0: "ok", 1: "one or more days failed, or a setup error", 2: _EXIT_USAGE},
        ("chasm prep sdo --dates 1112", "chasm train check --dataset 1112"),
    ),
    "prep sdo": CommandContract(
        "Convert AIA/HMI FITS into normalized float16 (8, 512, 512) cubes (.npy); with --raw, "
        "convert RAW 4096 px FITS into preprocessed 512 px FITS files (OUT/aia/<year>/<wl>/).",
        (
            Field("dryRun", _BOOL),
            Field("srcDir", _ST),
            Field("outDir", _ST),
            Field("raw", _BOOL, "--raw: files are converted, not cubes"),
            Field("calibrate", _BOOL, "--raw --calibrate: degradation correction, DN/s"),
            Field("found", _INT, "days selected (after --year/--dates); with --raw, maps seen"),
            Field("prepared", _INT, "--raw only: maps already 512 px, left alone"),
            Field("toProcess", _INT),
            Field("skipped", _INT, "output already exists (use --force)"),
            Field("done", _INT, "written in this run (0 on --dry-run)"),
            Field("failed", _INT),
            Field("limit", "integer|null"),
            Field(
                "failures",
                _ARR_O,
                "with --raw the error starts with the wavelength",
                (Field("date", _ST), Field("error", _STN)),
            ),
            Field(
                "plan",
                _ARR_O,
                "what a dry run would write (--raw: output is relative to outDir); else empty",
                (Field("date", _ST), Field("output", _ST)),
            ),
        ),
        {
            0: "ok",
            1: "one or more days failed, or a setup error (missing extra, correction table)",
            2: _EXIT_USAGE
            + "; also --raw with --out inside the source, or --calibrate without --raw",
        },
        ("chasm prep masks data/drawings --dates 1112",),
    ),
    "prep dates": CommandContract(
        "Derive the 1407, 1112 and 971 day lists from the tool selections and the SDO files, "
        "and compare them with the shipped chasm_swpc_<n>_dates.txt.",
        (
            Field("dryRun", _BOOL, "no list file was written"),
            Field("dataDir", _ST),
            Field("outDir", _ST),
            Field("rule", _ST, "counts | flag: how annotator-rejected days are found"),
            Field("maxSpreadSeconds", _NUM, "AIA maps further apart than this are time-shifted"),
            Field("years", _ARR_O, "one row per year", _FUNNEL_FIELDS),
            Field("total", "object", "the same fields over all years", _FUNNEL_FIELDS),
            Field(
                "lists",
                _ARR_O,
                "1407, 1112, 971 in that order",
                (
                    Field("name", _ST),
                    Field("days", _INT),
                    Field("file", _STN, "written list; null on --dry-run"),
                    Field("shipped", "integer|null", "days in the shipped file; null if absent"),
                    Field("identical", "boolean|null", "null when there is no shipped file"),
                    Field("onlyDerived", _ARR_S, "derived but not shipped"),
                    Field("onlyShipped", _ARR_S, "shipped but not derived"),
                    Field(
                        "notes",
                        _ARR_O,
                        "why each differing day differs",
                        (Field("date", _ST), Field("why", _ST)),
                    ),
                ),
            ),
            Field("flagQuirks", _ARR_S, "days whose stored All Detected flag contradicts counts"),
            Field(
                "problems",
                _ARR_O,
                "days that could not be classified (unreadable selection or FITS header)",
                (Field("date", _ST), Field("error", _ST)),
            ),
        ),
        {
            0: "ok (differences from the shipped lists are data, not failure)",
            1: "a day could not be classified, or --strict and a list differs",
            2: _EXIT_USAGE + "; no tool selections; --out inside --data-dir",
        },
        ("chasm train check --dataset 1112",),
    ),
    "runpod gpus": CommandContract(
        "List the GPUs you can rent for your volume's region, cheapest first.",
        (
            Field("cloud", _ST),
            Field("datacenter", _ST, "your volume's datacenter"),
            Field("scope", _ST, "inStock | all"),
            Field(
                "gpus",
                _ARR_O,
                fields=(
                    Field("id", _ST, "pass to `job submit --gpu`"),
                    Field("name", _ST),
                    Field("memoryGb", _INT),
                    Field("pricePerHour", _NUMN),
                    Field("availability", _STN),
                    Field("datacenterAvailability", _STN, "stock in your volume's datacenter"),
                ),
            ),
        ),
        {0: "listed (an empty list is not an error)", 1: "failed", 2: _EXIT_USAGE},
        ('chasm job submit -g "NVIDIA A40" --dry-run -- python -c pass',),
    ),
    "job submit": CommandContract(
        "Launch a detached GPU job; returns immediately with a job id.",
        _SUBMIT_FIELDS,
        {
            0: "launched (or --dry-run shown); with --wait, the job succeeded",
            1: "failed, refused (killswitch, audit log unwritable) or, with --wait, the job "
            "failed/was cancelled or the wait timed out",
            2: _EXIT_USAGE,
        },
        ("chasm job status <jobId>", "chasm job logs <jobId>", "chasm job download <jobId>"),
    ),
    "job wait": CommandContract(
        "Wait for a job to finish; progress on stderr, one final document on stdout.",
        (*_JOB_FIELDS, *_WAIT_FIELDS[0:1], *_WAIT_FIELDS[3:]),
        {
            0: "succeeded",
            1: "failed or cancelled, or the wait timed out / lost contact (job may still run)",
            2: "unknown job",
        },
        ("chasm job download <jobId>", "chasm job logs <jobId>", "chasm job cancel <jobId>"),
    ),
    "job list": CommandContract(
        "List jobs, newest first, with their state.",
        (Field("jobs", _ARR_O, fields=_JOB_FIELDS),),
        {0: "listed (no jobs is not an error)", 1: "failed"},
        ("chasm job status <jobId>",),
    ),
    "job status": CommandContract(
        "Show one job's state. Exit code mirrors the verdict.",
        (*_JOB_FIELDS, _FAILURE),
        {
            0: "pending, running or succeeded",
            1: "failed or cancelled",
            2: "unknown job or unreadable",
        },
        ("chasm job logs <jobId>", "chasm job download <jobId>", "chasm job cancel <jobId>"),
    ),
    "job reap": CommandContract(
        "Stop pods of finished or overdue jobs (the 'make sure nothing is billing' command).",
        (
            Field("dryRun", _BOOL),
            Field(
                "pods",
                _ARR_O,
                "pods that should not be running",
                (
                    Field("jobId", _ST),
                    Field("podId", _ST),
                    Field("podStatus", _ST),
                    Field("reason", _ST),
                    Field("hourlyCost", _NUMN),
                ),
            ),
            Field("stopped", _ARR_S, "pod ids terminated (empty on --dry-run)"),
            Field("errors", _ARR_S, "pods that could not be terminated"),
        ),
        {0: "nothing left running (or listed with --dry-run)", 1: "a pod could not be stopped"},
        ("chasm job list",),
    ),
    "job logs": CommandContract(
        "Show the end of a job's log (read from the volume).",
        (Field("jobId", _ST), Field("text", _ST, "control characters stripped")),
        {0: "ok", 1: "failed (for example no S3 keys)", 2: _EXIT_USAGE},
        ("chasm job status <jobId>",),
    ),
    "job download": CommandContract(
        "Download a job's artifacts, log and status from the volume.",
        (
            Field("jobId", _ST),
            Field("outDir", _ST),
            Field("files", _ARR_S, "local paths"),
            Field("totalBytes", _INT),
        ),
        {0: "downloaded", 1: "failed", 2: _EXIT_USAGE},
        (),
    ),
    "runpod upload": CommandContract(
        "Copy files or folders to the network volume (skips files already there).",
        (
            Field("dryRun", _BOOL),
            Field("prefix", _ST, "folder on the volume"),
            Field("force", _BOOL),
            Field(
                "sources",
                _ARR_O,
                fields=(
                    Field("source", _ST),
                    Field("destination", _ST),
                    Field("files", _INT),
                    Field("sizeBytes", _INT),
                ),
            ),
            Field("files", _INT, "total files considered"),
            Field("totalBytes", _INT),
            Field("uploaded", _INT, "0 on --dry-run"),
            Field("skipped", _INT, "already on the volume with the same size"),
            Field("bytesUploaded", _INT),
            Field("bytesSkipped", _INT),
        ),
        {0: "uploaded (or --dry-run shown)", 1: "failed (re-run to continue)", 2: _EXIT_USAGE},
        ("chasm job submit --dry-run -- ls /workspace",),
    ),
    "runpod ship": CommandContract(
        "Build chasm's wheel from the checkout and put it on the volume for pods to install.",
        (Field("dryRun", _BOOL), *_WHEEL_FIELDS),
        {0: "shipped, already there, or --dry-run shown", 1: "failed", 2: _EXIT_USAGE},
        ("chasm job submit --dry-run -- chasm --help",),
    ),
    "runpod volume list": CommandContract(
        "List your network volumes and whether chasm can use each (S3 API in its datacenter).",
        (
            Field(
                "volumes",
                _ARR_O,
                fields=(
                    Field("id", _ST),
                    Field("name", _ST),
                    Field("sizeGb", _INT),
                    Field("datacenter", _ST),
                    Field("type", _STN),
                    Field("s3Supported", _BOOL, "false: chasm can't upload to / read this volume"),
                    Field("configured", _BOOL, "is CHASM_RUNPOD_VOLUME_ID"),
                ),
            ),
        ),
        {0: "listed (an empty list is not an error)", 1: "failed", 2: _EXIT_USAGE},
        ("chasm runpod volume create --name chasm --size 10 --datacenter EU-RO-1 --dry-run",),
    ),
    "runpod volume create": CommandContract(
        "Create a network volume (billed monthly by size). Refused in datacenters without S3.",
        (
            Field("dryRun", _BOOL),
            Field("created", _BOOL),
            Field("name", _ST),
            Field("sizeGb", _INT),
            Field("datacenter", _ST),
            Field("estimatedMonthlyCost", _NUM, "USD; an estimate at about $0.07/GB-month"),
            Field("id", _STN, "null until created"),
            Field("env", "object|null", "CHASM_RUNPOD_VOLUME_ID / _DATACENTER to export"),
        ),
        {
            0: "created (or --dry-run shown)",
            1: "failed, or refused (killswitch, audit log unwritable, not confirmed)",
            2: "usage error, or a datacenter without Runpod's S3 API",
        },
        ("chasm runpod volume list",),
    ),
    "job cancel": CommandContract(
        "Terminate a job's pod now (files already on the volume are kept).",
        (Field("jobId", _ST), Field("cancelled", _BOOL)),
        {0: "terminated", 1: "no running pod, or failed", 2: _EXIT_USAGE},
        ("chasm job list",),
    ),
    "runpod setup": CommandContract(
        "First-time Runpod setup. In a terminal it is a wizard (hidden prompts; writes secrets "
        "only to ./.env after validation and confirmation); with --json, --no-input or without a "
        "TTY it is a read-only checklist that never prompts. Flags: --yes, --no-open, --no-input.",
        (
            Field("ready", _BOOL, "every required step is ok"),
            Field(
                "steps",
                _ARR_O,
                "in order",
                (
                    Field("id", _ST, "account, api_key, s3_keys, volume, datacenter, ..."),
                    Field("title", _ST),
                    Field("status", _ST, "ok, missing or blocked (waiting on an earlier step)"),
                    Field("detail", _ST, "one line, never a secret"),
                    Field("requires", _ST, "human (console) or chasm"),
                    Field("required", _BOOL, "false for optional steps"),
                    Field("instructions", _ST),
                    Field("fixCommand", _STN, "a chasm command that does the step"),
                    Field("costNote", _STN),
                ),
            ),
            Field("envBlock", _ST, "a ready-to-paste .env with placeholders for the keys"),
            Field("envWritten", _ARR_S, "names appended by --write-env"),
            Field("interactive", _BOOL, "always false in --json: the wizard never runs"),
        ),
        {0: "ready", 1: "something required is not set up yet", 2: _EXIT_USAGE},
        ("chasm runpod setup --json",),
    ),
    "gui": CommandContract(
        "Start the annotation web app on this machine (prints one record at startup, then serves).",
        (
            Field("url", _ST, "open this in a browser"),
            Field("host", _ST),
            Field("port", _INT),
            Field("drawingsDir", _ST),
            Field("samMasksDir", _ST),
            Field("saveDir", _ST),
            Field("drawings", _INT, "drawings found"),
            Field("annotated", _INT, "drawings that already have an annotation file"),
            Field("staticBuilt", _BOOL, "false: only a placeholder page is served"),
        ),
        {0: "stopped by the user", 1: "failed to start (missing extra, ...)", 2: _EXIT_USAGE},
        (),
    ),
    "swpc list": CommandContract(
        "List the SWPC (Boulder) full-sun drawings NGDC has for a year (twelve month pages).",
        (
            Field("year", _INT),
            Field("baseUrl", _ST),
            Field("total", _INT),
            Field("months", _ARR_O, fields=(Field("month", _INT), Field("files", _INT))),
            Field(
                "files",
                _ARR_O,
                "one per time; a time offered as JPG and PDF is listed once, as JPG",
                (
                    Field("name", _ST),
                    Field("kind", _ST, "jpg | pdf (what the server has)"),
                    Field("day", _ST, "YYYY-MM-DD"),
                    Field("url", _ST),
                ),
            ),
        ),
        {0: "listed (a year with no drawings is not an error)", 1: "failed", 2: _EXIT_USAGE},
        ("chasm swpc download --year 2017 --dry-run",),
    ),
    "swpc download": CommandContract(
        "Download a year of SWPC drawings as JPG files named like data/drawings (resumable, skips "
        "files already there, PDFs rendered to JPG). --dry-run reads the listing, saves nothing.",
        (
            Field("year", _INT),
            Field("outDir", _ST, "files go to <outDir>/<year>/"),
            Field("convert", _BOOL, "PDFs are rendered to JPG"),
            Field("dryRun", _BOOL),
            Field("limit", "integer|null"),
            Field("found", _INT, "drawings NGDC lists for the year"),
            Field("selected", _INT, "after --limit"),
            Field("toDownload", _INT, "selected and not yet in outDir"),
            Field("skipped", _INT, "already in outDir"),
            Field("downloaded", _INT, "0 on --dry-run"),
            Field("failed", _INT),
            Field(
                "items",
                _ARR_O,
                "per drawing",
                (
                    Field("name", _ST),
                    Field("status", _ST, "planned (dry run) | downloaded | skipped | failed"),
                    Field("error", _STN, "control characters stripped"),
                ),
            ),
        ),
        {0: "ok", 1: "one or more drawings failed, or a setup error", 2: _EXIT_USAGE},
        ("chasm sdo plan --year 2017 --drawings processed_data/drawings",),
    ),
    "sdo plan": CommandContract(
        "Show the JSOC queries a download would make for the days of a dates file or of the "
        "drawings of a year, with the tolerance rule and a request estimate. Offline.",
        (
            Field("days", _INT),
            Field("channels", "array<number>", "94 131 171 193 211 304 335 and HMI 6173"),
            Field("outDir", _ST),
            Field("toleranceMinutes", _NUM),
            Field("toleranceRule", _ST),
            Field("maps", _INT, "days x channels"),
            Field("present", _INT, "512 px maps already in outDir"),
            Field("toFetch", _INT),
            Field("estimatedRequests", _INT, "lower bound: 3 per map, status checks not counted"),
            Field(
                "queries",
                _ARR_O,
                "one per day and channel",
                (
                    Field("day", _ST),
                    Field("time", _ST, "HH:MM UTC the record is requested for"),
                    Field("wavelength", _INT),
                    Field("query", _ST, "the JSOC record set"),
                    Field("output", _ST, "relative to outDir"),
                    Field("exists", _BOOL),
                ),
            ),
        ),
        {0: "planned", 2: _EXIT_USAGE + "; or no day could be selected"},
        ("chasm sdo download --dry-run",),
    ),
    "sdo download": CommandContract(
        "Download SDO maps from JSOC (drms) and write the 512 px FITS maps "
        "<out>/aia/<year>/<wavelength>/<day>.fits, converted exactly like `prep sdo --raw`. "
        "Needs the JSOC e-mail (--email or CHASM_JSOC_EMAIL, never output). --dry-run contacts "
        "nothing; a real run needs --yes or a terminal confirmation.",
        (
            Field("dryRun", _BOOL),
            Field("outDir", _ST),
            Field("keepFull", _BOOL),
            Field("toleranceMinutes", _NUM),
            Field("workers", _INT),
            Field("days", _INT),
            Field("channels", "array<number>"),
            Field("maps", _INT, "days x channels"),
            Field("present", _INT, "already in outDir"),
            Field("toFetch", _INT),
            Field("estimatedRequests", _INT, "lower bound: 3 per map, status checks not counted"),
            Field("done", _INT, "maps written in this run (0 on --dry-run)"),
            Field("skipped", _INT),
            Field("unavailable", _INT, "no JSOC record within the tolerance"),
            Field("failed", _INT),
            Field(
                "problems",
                _ARR_O,
                "the unavailable and failed maps",
                (
                    Field("day", _ST),
                    Field("wavelength", _INT),
                    Field("status", _ST, "unavailable | failed"),
                    Field("error", _ST, "control characters stripped"),
                ),
            ),
            Field(
                "plan",
                _ARR_O,
                "what a dry run would fetch; empty otherwise",
                (
                    Field("day", _ST),
                    Field("time", _ST),
                    Field("wavelength", _INT),
                    Field("query", _ST),
                    Field("output", _ST),
                    Field("exists", _BOOL),
                ),
            ),
        ),
        {
            0: "ok (or --dry-run shown)",
            1: "a map was unavailable or failed, or a setup error (missing extra)",
            2: _EXIT_USAGE + "; or no JSOC e-mail given",
        },
        ("chasm train check --dataset 1112",),
    ),
    "schema": CommandContract(
        "Print this contract: every command, its flags, data fields and exit codes.",
        (
            Field(
                "conventions",
                "object",
                "rules that hold for every command: what stdout holds with --json, and how "
                "failures are reported (stderr plus a non-zero exit code)",
            ),
            Field(
                "commands",
                "object",
                "keyed by command path, e.g. `job status`",
            ),
        ),
        {0: "printed", 2: "unknown command"},
        ("chasm schema job status",),
    ),
}


# ---- introspection ----------------------------------------------------------------------


# typer vendors its own copy of click, so there is no public `click` to import here: the
# command tree is walked by duck typing (`.commands`, `.hidden`, `.params`).
CliCommand = Any


def iter_commands(root: CliCommand) -> Iterator[tuple[str, CliCommand]]:
    """Every non-hidden leaf command as ("job status", command), depth first."""

    def walk(prefix: str, cmd: CliCommand) -> Iterator[tuple[str, CliCommand]]:
        subs = getattr(cmd, "commands", None)
        if subs:
            for name, sub in sorted(subs.items()):
                if not getattr(sub, "hidden", False):
                    yield from walk(f"{prefix} {name}".strip(), sub)
        elif prefix:
            yield prefix, cmd

    yield from walk("", root)


def _plain(value: object) -> Any:
    """A JSON-safe default, or None for anything that is not a plain scalar."""
    if isinstance(value, Enum):
        return _plain(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bool | int | float | str) or value is None:
        return value
    return None


def _type_name(annotation: object) -> str:
    """JSON-ish name for a parameter's python annotation (`int | None` -> integer)."""
    origin = get_origin(annotation)
    if origin is not None:
        args = [a for a in get_args(annotation) if a is not type(None)]
        return _type_name(args[0]) if args else "string"
    if isinstance(annotation, type):
        if issubclass(annotation, Enum):
            return "choice: " + " | ".join(str(m.value) for m in annotation)
        if issubclass(annotation, bool):
            return "boolean"
        for base, name in ((int, "integer"), (float, "number"), (Path, "path")):
            if issubclass(annotation, base):
                return name
    return "string"


def _flag(param: Any) -> dict[str, Any]:
    is_option = getattr(param, "param_type_name", "option") == "option"
    names = list(getattr(param, "opts", [])) if is_option else []
    multiple = bool(param.multiple) or getattr(param, "nargs", 1) == -1
    long = max(names, key=len) if names else param.name
    entry: dict[str, Any] = {
        "name": long,
        "kind": "option" if is_option else "argument",
        "type": _type_name(getattr(getattr(param, "type_descriptor", None), "annotation", None)),
        "required": bool(param.required),
        "multiple": multiple,
        "default": None if multiple else _plain(param.default),
        "env": param.envvar if isinstance(param.envvar, str) else None,
        "description": getattr(param, "help", None) or "",
    }
    if len(names) > 1:
        entry["aliases"] = [n for n in names if n != long]
    return entry


def _fields(fields: Fields) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for f in fields:
        item: dict[str, Any] = {"name": f.name, "type": f.type}
        if f.description:
            item["description"] = f.description
        if f.fields:
            item["fields"] = _fields(f.fields)
        out.append(item)
    return out


def entry_for(path: str, cmd: CliCommand | None = None) -> dict[str, Any]:
    """The schema entry for one command (flags only when the live command is given)."""
    spec = CONTRACT[path]
    entry: dict[str, Any] = {
        "summary": spec.summary,
        "data": _fields(spec.data),
        "exitCodes": {str(code): meaning for code, meaning in sorted(spec.exit_codes.items())},
        "nextSteps": list(spec.next_steps),
    }
    if spec.variants:
        entry["dataVariants"] = {flag: _fields(f) for flag, f in spec.variants.items()}
    if cmd is not None:
        entry["flags"] = [_flag(p) for p in cmd.params if p.name not in ("help",)]
    return entry


def build_schema(root: CliCommand, selector: list[str] | None = None) -> dict[str, Any]:
    """Schema entries for all commands, or for those matching `selector` (a command path or a
    group prefix such as `job`). Raises `KeyError` if nothing matches."""
    wanted = " ".join(selector or []).strip()
    entries: dict[str, Any] = {}
    for path, cmd in iter_commands(root):
        if wanted and path != wanted and not path.startswith(f"{wanted} "):
            continue
        entries[path] = entry_for(path, cmd) if path in CONTRACT else {"flags": []}
    if not entries:
        raise KeyError(wanted)
    return entries
