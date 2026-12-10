"""`chasm train` — the CHASM-SWPC training data: what exists, what is missing."""

import logging
import math
from collections import Counter
from enum import Enum, StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from chasm.commands import train_paper
from chasm.data import dates as dates_mod
from chasm.data.errors import DataError
from chasm.data.sdo import WAVELENGTHS, Missing, SdoDataset
from chasm.ui import (
    JsonOpt,
    confirm_or_fail,
    console_for,
    emit_json,
    fail,
    guard_output,
    help_when_bare,
    human_size,
    out,
    safe_text,
    strip_control,
    warn,
)

log = logging.getLogger(__name__)

app = typer.Typer(
    help="Inspect the CHASM-SWPC data, train the detector (locally or on Runpod), score models."
)

# Enum so an unknown variant is a usage error (exit 2), built from the one list in chasm.data.
Variant = Enum("Variant", {f"v{n}": n for n in dates_mod.DATASETS}, type=str)  # type: ignore[misc]

_DEFAULT_VARIANT = Variant("1112")

DataDirOpt = Annotated[
    Path,
    typer.Option(
        "--data-dir",
        "-d",
        file_okay=False,
        help="Folder holding aia/, the masks and the *_dates.txt files.",
        envvar="CHASM_TRAIN_DATA_DIR",
    ),
]


BatchStatsOpt = Annotated[
    bool,
    typer.Option(
        "--batch-stats",
        help="Normalize each day with its own BatchNorm statistics instead of the stored ones. "
        "Needed for the published 971 model: its stored statistics give IoU 0.19, its saved "
        "predictions and this flag give about 0.5. The 1112 and 1407 models do not need it.",
    ),
]

ExtraAiaOpt = Annotated[
    list[Path] | None,
    typer.Option(
        "--extra-aia-dir",
        file_okay=False,
        help="Overlay folder with aia/<year>/<wavelength>/<date>.fits (e.g. the output of "
        "`chasm prep sdo --raw`). Searched before the data folder; repeatable. Never written.",
        envvar="CHASM_TRAIN_EXTRA_AIA_DIR",
    ),
]


class Split(StrEnum):
    test = "test"
    train = "train"


class BandMode(StrEnum):
    header = "header"
    fixed = "fixed"


class MetricsMode(StrEnum):
    pooled = "pooled"
    paper = "paper"


class Device(StrEnum):
    auto = "auto"
    cpu = "cpu"
    cuda = "cuda"


@app.callback(invoke_without_command=True)
def _group(ctx: typer.Context) -> None:
    help_when_bare(ctx)


def _per_year(days: list[str]) -> list[dict[str, int]]:
    counts = Counter(dates_mod.year_of(d) for d in days)
    return [{"year": y, "days": counts[y]} for y in sorted(counts)]


def _summary(
    name: str, data_dir: Path, sdo: SdoDataset, cache: dict[str, Missing]
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": name,
        "available": False,
        "days": 0,
        "perYear": [],
        "trainDays": 0,
        "testDays": 0,
        "testPerYear": [],
        "complete": 0,
        "incomplete": 0,
        "error": None,
    }
    try:
        days = dates_mod.read_dates(dates_mod.dates_file(data_dir, name))
    except DataError as exc:
        entry["error"] = str(exc)
        return entry
    train, test = dates_mod.split_by_month(days)
    for day in days:
        if day not in cache:
            cache[day] = sdo.missing(day)
    incomplete = sum(1 for d in days if not cache[d].ok)
    entry.update(
        available=True,
        days=len(days),
        perYear=_per_year(days),
        trainDays=len(train),
        testDays=len(test),
        testPerYear=_per_year(test),
        complete=len(days) - incomplete,
        incomplete=incomplete,
    )
    return entry


@app.command("list")
def list_datasets(
    data_dir: DataDirOpt = Path("data"),
    extra_aia_dir: ExtraAiaOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """List the dataset variants with day counts, train/test split and file coverage."""
    sdo = SdoDataset(data_dir, extra_aia_dir or ())
    cache: dict[str, Missing] = {}
    rows = [_summary(n, data_dir, sdo, cache) for n in dates_mod.DATASETS]
    if json_out:
        emit_json(
            "train list",
            {"dataDir": str(data_dir), "datasets": rows},
            ["chasm train check --dataset 1112"],
        )
        return

    table = Table(title="CHASM-SWPC dataset variants")
    for col in ("dataset", "days", "per year", "train", "test", "complete"):
        table.add_column(col, justify="left" if col in ("dataset", "per year") else "right")
    for r in rows:
        if not r["available"]:
            table.add_row(r["name"], "?", safe_text(str(r["error"])), "", "", "")
            continue
        years = "  ".join(f"{p['year']}:{p['days']}" for p in r["perYear"])
        table.add_row(
            r["name"],
            str(r["days"]),
            years,
            str(r["trainDays"]),
            str(r["testDays"]),
            f"{r['complete']}/{r['days']}",
        )
    out.print(table)
    out.print("Train is January-October, test November-December. Next: chasm train check")


@app.command()
def check(
    dataset: Annotated[
        Variant,
        typer.Option("--dataset", help="Dataset variant to verify.", envvar="CHASM_TRAIN_DATASET"),
    ] = _DEFAULT_VARIANT,
    data_dir: DataDirOpt = Path("data"),
    limit: Annotated[
        int,
        typer.Option("--limit", min=1, max=1000, help="Most missing days to list."),
    ] = 10,
    extra_aia_dir: ExtraAiaOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Verify every file the variant needs exists (8 FITS maps and the mask per day).

    Exits 1 when anything is missing and lists the first missing days.
    """
    name = str(dataset.value)
    try:
        days = dates_mod.read_dates(dates_mod.dates_file(data_dir, name))
    except DataError as exc:
        raise fail(str(exc)) from exc
    sdo = SdoDataset(data_dir, extra_aia_dir or ())
    gaps = sdo.coverage(days)
    missing_fits = sum(len(g.wavelengths) for g in gaps)
    missing_masks = sum(1 for g in gaps if g.mask)
    ok = not gaps
    shown: list[dict[str, Any]] = [
        {"date": g.date, "wavelengths": list(g.wavelengths), "mask": g.mask} for g in gaps[:limit]
    ]
    if json_out:
        emit_json(
            "train check",
            {
                "dataset": name,
                "dataDir": str(data_dir),
                "days": len(days),
                "complete": len(days) - len(gaps),
                "ok": ok,
                "missingFits": missing_fits,
                "missingMasks": missing_masks,
                "missing": shown,
            },
            ["chasm train list"] if ok else ["chasm zenodo download aia.tar.gz"],
        )
    elif ok:
        out.print(
            f"[green]{name}: all {len(days)} days complete[/green] "
            f"({len(WAVELENGTHS)} FITS files and a mask each)"
        )
    else:
        out.print(
            f"{name}: {len(gaps)} of {len(days)} days incomplete "
            f"({missing_fits} FITS files, {missing_masks} masks missing)"
        )
        for item in shown:
            waves = ",".join(str(w) for w in item["wavelengths"]) or "-"
            out.print(
                f"  {item['date']}  fits: {waves}  mask: {'MISSING' if item['mask'] else 'ok'}"
            )
        if len(gaps) > limit:
            out.print(f"  ... and {len(gaps) - limit} more")
    if not ok:
        raise typer.Exit(1)


# ------------------------------------------------------------------------------------ eval


def _num(value: float | None) -> float | None:
    """A finite float for JSON (NaN and infinity become null)."""
    return None if value is None or not math.isfinite(value) else float(value)


def _take(days: list[str], limit: int | None) -> list[str]:
    """At most `limit` days, evenly spread over the list (so a few days cover every year)."""
    if limit is None or limit >= len(days):
        return days
    step = (len(days) - 1) / max(limit - 1, 1)
    return [days[round(i * step)] for i in range(limit)]


def _parse_threshold(text: str) -> float | None:
    """None for "optimize", else a float in [0, 1]; raises a usage error otherwise."""
    if text.strip().lower() == "optimize":
        return None
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0.0 <= value <= 1.0:
        raise fail(f"--threshold must be a number between 0 and 1, or 'optimize' (got {text!r})", 2)
    return value


def _eval_progress(con: Any, label: str) -> Progress:
    return Progress(
        TextColumn(f"[bold]{label}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=con,
    )


def _result_rows(
    result: Any, thresholds: dict[str, list[tuple[str, float]]], metrics_mode: str = "pooled"
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for region, entries in thresholds.items():
        for kind, value in entries:
            scores = result.scores[region][value]
            head = scores.zero_filled if metrics_mode == "paper" else scores.pooled
            rows.append(
                {
                    "region": region,
                    "thresholdKind": kind,
                    "threshold": float(value),
                    "accuracy": _num(head["accuracy"]),
                    "tss": _num(head["tss"]),
                    "iou": _num(head["iou"]),
                    "pooled": {k: _num(v) for k, v in scores.pooled.items()},
                    "perDay": {k: _num(v) for k, v in scores.per_day.items()},
                    "perDayZeroFilled": {k: _num(v) for k, v in scores.zero_filled.items()},
                    "counts": {
                        "tp": scores.counts.tp,
                        "fp": scores.counts.fp,
                        "fn": scores.counts.fn,
                        "tn": scores.counts.tn,
                    },
                }
            )
    return rows


def _resolve_model(model: Path) -> Path:
    """`--model` as a local path, or the cached folder of a Hugging Face repo id."""
    from chasm import hf

    try:
        return hf.resolve_model(model)
    except hf.HubError as exc:
        raise fail(str(exc)) from exc


def _label(model: Path | None, predictions: Path | None, dataset: str) -> str:
    source = model if model is not None else predictions
    return f"{source.stem if source is not None else dataset}-vs-SWPCDATA"


def _print_eval(con: Any, data: dict[str, Any]) -> None:
    table = Table(
        title=f"{data['dataset']} {data['split']} split: {data['evaluatedDays']} day(s)",
        show_edge=False,
        pad_edge=False,
    )
    paper = data["metrics"] == "paper"
    for col in ("region", "thr", "acc", "TSS", "IoU", "acc/d", "TSS/d", "IoU/d"):
        table.add_column(col, justify="left" if col == "region" else "right", no_wrap=True)
    names = {"full": "full", "band": "band"}

    def f(v: float | None) -> str:
        return "-" if v is None else f"{v:.4f}"

    for r in data["results"]:
        per = r["perDay"]
        label = names[r["region"]] + (" (opt)" if r["thresholdKind"] == "optimized" else "")
        table.add_row(
            label,
            f"{r['threshold']:.4f}",
            f(r["accuracy"]),
            f(r["tss"]),
            f(r["iou"]),
            f(per["accuracy"]),
            f(per["tss"]),
            f(per["iou"]),
        )
    con.print(table)
    if paper:
        con.print(
            "acc, TSS, IoU: each day scored, then averaged, with an undefined sensitivity or IoU "
            "counted as 0 (--metrics paper). /d: the same, leaving undefined days out."
        )
    else:
        con.print("acc, TSS, IoU: counts pooled over days. /d: each day scored, then averaged.")
    comp = data["comparison"]
    if comp:
        con.print(
            f"Against the saved predictions ({comp['days']} day(s), threshold "
            f"{comp['threshold']:.4f}): max |diff| {_num(comp['maxAbsDiff']):.4f} "
            f"(worst {comp['worstDay']}), mean |diff| {_num(comp['meanAbsDiff']):.5f}, "
            f"{100 * (comp['agreement'] or 0):.3f}% of pixels agree."
        )


@app.command("eval")
def eval_model(
    model: Annotated[
        Path | None,
        typer.Option(
            "--model",
            "-m",
            help="A published CHASM-SWPC .pt model, a checkpoint from `chasm train run` "
            "(final_model.pt), a safetensors folder, or a Hugging Face repo id such as "
            "chopbeck/chasm-swpc-1112.",
        ),
    ] = None,
    predictions: Annotated[
        Path | None,
        typer.Option(
            "--predictions",
            file_okay=False,
            help="Score a folder of saved <date>.npy predictions instead of running a model.",
        ),
    ] = None,
    dataset: Annotated[
        Variant,
        typer.Option(
            "--dataset", help="Dataset variant whose days to score.", envvar="CHASM_TRAIN_DATASET"
        ),
    ] = _DEFAULT_VARIANT,
    split: Annotated[
        Split, typer.Option("--split", help="test = November-December, train = January-October.")
    ] = Split.test,
    threshold: Annotated[
        str,
        typer.Option(
            "--threshold",
            help="0.5, another number in [0, 1], 'optimize' (search the train split for the "
            "threshold maximizing mean(accuracy, TSS, IoU) per region; runs the model on all "
            "train days; also scores 0.5) or 'search' (the authors' search: pooled pixel counts, "
            "candidates = percentiles of the outputs >= 0.5, the best threshold PER METRIC "
            "(TSS, accuracy, IoU, Dice) on --search-months; each is scored on the split).",
        ),
    ] = "0.5",
    search_months: Annotated[
        str | None,
        typer.Option(
            "--search-months",
            help="With --threshold search: the calendar months to search, e.g. 11,12 (what the "
            "authors' script did: the test months) or 1,2,...,10 (what the paper text says). "
            "Default: the train months 1-10. Days come from the whole dataset, not --split.",
        ),
    ] = None,
    candidates: Annotated[
        int | None,
        typer.Option(
            "--candidates",
            min=2,
            max=100_000,
            help="Threshold candidates of --threshold search (default 200, as the authors' "
            "first run; they also ran 1000) or optimize (default 1000, or 200 with --metrics "
            "paper).",
        ),
    ] = None,
    search_floor: Annotated[
        float,
        typer.Option(
            "--search-floor",
            min=0.0,
            max=1.0,
            help="With --threshold search: only outputs >= this value make candidates. 0.5 is "
            "the authors' script default; the runs behind their result files used 0 (then the "
            "candidates are percentiles of all pixels, so few lie above 0.5, and the search "
            "keeps every pixel in memory: about 5 bytes each).",
        ),
    ] = 0.5,
    per_image_csv: Annotated[
        Path | None,
        typer.Option(
            "--per-image-csv",
            dir_okay=False,
            help="Write one row per scored day (accuracy, TSS, IoU, Dice, POD, FAR, TP, FP, FN, "
            "TN; full frame and central band) at one threshold: the number given, else the "
            "optimized one (full frame), else the IoU-best of the search. Also writes "
            "<name>.summary.csv, the mean over the November-December rows (the authors' "
            "create_table.py). Strict >, as the authors.",
        ),
    ] = None,
    latex: Annotated[
        Path | None,
        typer.Option(
            "--latex",
            dir_okay=False,
            help="Write the small LaTeX summary table (full frame and central band, mean "
            "IoU/accuracy/Dice/TSS over the November-December days), like csv_to_latex_table.py.",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit", min=1, help="Score only N days, evenly spread over the split (and train)."
        ),
    ] = None,
    compare_predictions: Annotated[
        Path | None,
        typer.Option(
            "--compare-predictions",
            file_okay=False,
            help="With --model: also compare the probabilities with this folder of <date>.npy "
            "(e.g. data/chasm_swpc_model_predictions/predictions/CHASM_1112_predictions).",
        ),
    ] = None,
    data_dir: DataDirOpt = Path("data"),
    extra_aia_dir: ExtraAiaOpt = None,
    cubes_dir: Annotated[
        Path,
        typer.Option(
            "--cubes-dir",
            file_okay=False,
            help="Cached input cubes (from `chasm prep sdo`); used for the days that have one, "
            "the rest is read from the FITS files.",
            envvar="CHASM_TRAIN_CUBES_DIR",
        ),
    ] = Path("processed_data/train_inputs/cubes"),
    device: Annotated[
        Device,
        typer.Option("--device", help="Where to run the model.", envvar="CHASM_TRAIN_DEVICE"),
    ] = Device.auto,
    band_option: Annotated[
        BandMode | None,
        typer.Option(
            "--band",
            help="Central band: header = +-400 arcsec from each day's RSUN_OBS (the default "
            "of the tables), fixed = the old columns 160:351 (the default of "
            "--per-image-csv and --latex, as the authors).",
        ),
    ] = None,
    zero_outside_disk: Annotated[
        bool,
        typer.Option(
            "--zero-outside-disk/--keep-outside-disk",
            help="Set probabilities beyond one solar radius to 0 (the published detector does "
            "this to its maps; the original validation code did not).",
        ),
    ] = False,
    metrics_mode: Annotated[
        MetricsMode,
        typer.Option(
            "--metrics",
            help="pooled = counts summed over days, 1000 threshold candidates. paper = the "
            "authors' table script: each day scored, undefined ratios as 0, then averaged; "
            "200 threshold candidates. Both are always in the JSON.",
            envvar="CHASM_TRAIN_METRICS",
        ),
    ] = MetricsMode.pooled,
    batch_stats: BatchStatsOpt = False,
    allow_skipped: Annotated[
        bool,
        typer.Option(
            "--allow-skipped",
            help="Exit 0 even when some days could not be read (they are listed).",
        ),
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """Score a model on the CHASM-SWPC days: accuracy, TSS and IoU, full frame and central band.

    Runs the model at 512x512 on CPU or GPU, one day at a time, on inputs built from the FITS
    maps exactly as in training (asinh stretch, x*2-1). Days with a raw 4096 px map (140 of the
    1112 variant) cannot be scored yet: they are listed under `skipped` and make the exit code 1
    unless --allow-skipped is given.
    """
    if (model is None) == (predictions is None):
        raise fail("Give exactly one of --model and --predictions", 2)
    if compare_predictions is not None and model is None:
        raise fail("--compare-predictions needs --model", 2)
    if per_image_csv is not None:
        guard_output("--per-image-csv", per_image_csv, data_dir)
    if latex is not None:
        guard_output("--latex", latex, data_dir)
    search_mode = threshold.strip().lower() == "search"
    fixed = None if search_mode else _parse_threshold(threshold)
    if not search_mode and (search_months is not None or search_floor != 0.5):
        raise fail("--search-months and --search-floor need --threshold search", 2)
    if candidates is not None and fixed is not None:
        raise fail("--candidates needs --threshold optimize or search", 2)
    band = band_option or BandMode.header
    name = str(dataset.value)
    try:
        all_days = dates_mod.read_dates(dates_mod.dates_file(data_dir, name))
    except DataError as exc:
        raise fail(str(exc)) from exc
    train_days, test_days = dates_mod.split_by_month(all_days)
    days = _take(test_days if split is Split.test else train_days, limit)
    if not days:
        raise fail(f"{name} has no {split.value} days")

    con = console_for(json_out, out)
    try:
        from chasm.train import evaluate as ev
        from chasm.train import paper

        predict = None
        device_name: str | None = None
        model_kind: str | None = None
        if model is not None:
            from chasm.train import compat, export
            from chasm.train import predict as predict_mod

            try:
                device_name = predict_mod.resolve_device(device.value)
                loaded, model_kind = export.load_model_any(_resolve_model(model))
            except (ValueError, compat.ModelFileError) as exc:
                raise fail(str(exc)) from exc
            predict = predict_mod.ModelPredictor(loaded, device_name, batch_stats)
        source = ev.DaySource(
            data_dir,
            predict=predict,
            predictions_dir=predictions,
            cubes_dir=cubes_dir,
            extra_aia_dirs=extra_aia_dir or (),
            band=band.value,
            zero_outside_disk=zero_outside_disk,
        )

        thresholds: dict[str, list[tuple[str, float]]]
        optimization: dict[str, Any] | None = None
        search: dict[str, Any] | None = None
        if search_mode:
            try:
                months = (
                    paper.parse_months(search_months)
                    if search_months is not None
                    else tuple(sorted(set(range(1, 13)) - dates_mod.TEST_MONTHS))
                )
            except ValueError as exc:
                raise fail(str(exc), 2) from exc
            searched = _take(paper.days_in_months(all_days, months), limit)
            if not searched:
                raise fail(f"{name} has no days in months {','.join(map(str, months))}")
            n_cand = candidates or ev.PAPER_CANDIDATES
            with _eval_progress(con, "search days") as progress:
                task = progress.add_task("search", total=len(searched))
                try:
                    found, search_skipped = paper.search_days(
                        source,
                        searched,
                        n_candidates=n_cand,
                        floor=search_floor,
                        on_day=lambda _d: progress.advance(task),
                    )
                except (DataError, ValueError) as exc:
                    raise fail(str(exc)) from exc
            thresholds = {
                r: [("fixed", 0.5)]
                + [(f"search-{m}", found[r].best[m].threshold) for m in paper.METRICS]
                for r in ev.REGIONS
            }
            search = train_paper.search_data(
                months, searched, search_skipped, n_cand, search_floor, found
            )
            if search_skipped:
                warn(f"{len(search_skipped)} searched day(s) could not be read and were left out")
        elif fixed is None:
            train_used = _take(train_days, limit)
            with _eval_progress(con, "train split") as progress:
                task = progress.add_task("search", total=len(train_used))
                try:
                    best, train_skipped = ev.search_thresholds(
                        source,
                        train_used,
                        n_candidates=candidates
                        or (
                            ev.PAPER_CANDIDATES
                            if metrics_mode is MetricsMode.paper
                            else ev.DEFAULT_CANDIDATES
                        ),
                        on_day=lambda _d: progress.advance(task),
                    )
                except (DataError, ValueError) as exc:
                    raise fail(str(exc)) from exc
            thresholds = {r: [("fixed", 0.5), ("optimized", best[r].threshold)] for r in ev.REGIONS}
            optimization = {
                "trainDays": len(train_used),
                "skippedDays": len(train_skipped),
                "candidates": {r: best[r].candidates for r in ev.REGIONS},
            }
            if train_skipped:
                warn(f"{len(train_skipped)} train day(s) could not be read and were left out")
        else:
            thresholds = {r: [("fixed", fixed)] for r in ev.REGIONS}

        table: paper.ImageTable | None = None
        table_kind = "fixed"
        if per_image_csv is not None or latex is not None:
            kind, report = train_paper.report_threshold(thresholds["full"])
            table = paper.ImageTable(
                report, paper.fixed_band_mask() if band_option is None else None
            )
            table_kind = kind

        with _eval_progress(con, f"{split.value} split") as progress:
            task = progress.add_task("score", total=len(days))
            result = ev.score_days(
                source,
                days,
                {r: [v for _k, v in entries] for r, entries in thresholds.items()},
                compare_dir=compare_predictions,
                compare_threshold=0.5 if fixed is None else fixed,
                on_day=lambda _d: progress.advance(task),
                on_loaded=table.add if table is not None else None,
            )
    except ImportError as exc:
        extra = "ml" if exc.name == "torch" else "train"
        raise fail(f"Missing dependencies ({exc.name}). Run: uv sync --extra {extra}") from exc

    if not result.evaluated:
        reasons = "; ".join(f"{s.date}: {s.reason}" for s in result.skipped[:3])
        raise fail(f"No day could be scored. {reasons}")
    skipped = [{"date": s.date, "reason": strip_control(s.reason)} for s in result.skipped]
    ok = not skipped
    data: dict[str, Any] = {
        "dataset": name,
        "dataDir": str(data_dir),
        "split": split.value,
        "source": {
            "kind": "model" if model is not None else "predictions",
            "path": str(model if model is not None else predictions),
            "device": device_name,
            "modelKind": model_kind,
        },
        "band": band.value,
        "zeroOutsideDisk": zero_outside_disk,
        "requestedDays": len(days),
        "evaluatedDays": len(result.evaluated),
        "skipped": skipped,
        "metrics": metrics_mode.value,
        "thresholdMode": "search" if search_mode else "fixed" if fixed is not None else "optimize",
        "optimization": optimization,
        "search": search,
        "perImage": None,
        "results": _result_rows(result, thresholds, metrics_mode.value),
        "comparison": None,
        "cubes": {"fromCache": source.cubes_from_cache, "fromFits": source.cubes_from_fits},
        "ok": ok,
    }
    if result.comparison is not None and result.comparison.days:
        summary = result.comparison.summary()
        data["comparison"] = {
            k: (_num(v) if isinstance(v, float) else v) for k, v in summary.items()
        }
    if table is not None:
        try:
            data["perImage"] = train_paper.write_per_image(
                table, table_kind, per_image_csv, latex, label=_label(model, predictions, name)
            )
        except OSError as exc:
            raise fail(f"Cannot write the per-image files: {exc}") from exc
    if json_out:
        emit_json("train eval", data, ["chasm train check --dataset " + name])
    else:
        _print_eval(con, data)
        train_paper.print_extras(con, data)
    if skipped:
        shown = "; ".join(f"{s['date']}" for s in skipped[:5])
        more = f" and {len(skipped) - 5} more" if len(skipped) > 5 else ""
        warn(
            f"{len(skipped)} of {len(days)} day(s) were not scored ({shown}{more}): "
            f"{safe_text(skipped[0]['reason'])}"
        )
        if not allow_skipped:
            raise typer.Exit(1)


def _register_predict() -> None:
    """`train predict` lives in train_predict.py; registered here so --help lists it after eval."""
    from chasm.commands import train_predict

    app.command("predict")(train_predict.predict)


_register_predict()


# ------------------------------------------------------------------------------------- run


def _make_params(max_resolution: int, seed: int | None, legacy: bool) -> Any:
    """The paper's parameters cut at `max_resolution` (tests replace this with a tiny network)."""
    from dataclasses import replace

    from chasm.train.params import TrainParams

    base = TrainParams()
    params = base if max_resolution == base.max_resolution else base.truncated(max_resolution)
    return replace(params, seed=seed, legacy_param_group_lr=legacy)


def _stage_rows(params: Any, n_days: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for stage in params.stages():
        batch, epochs = params.batch_size(stage.resolution), params.epochs(stage.resolution)
        rows.append(
            {
                "index": stage.index,
                "resolution": stage.resolution,
                "fade": stage.fade,
                "batch": batch,
                "epochs": epochs,
                "iterations": epochs * math.ceil(n_days / batch) if n_days else 0,
                "seconds": None,
                "lastLoss": None,
            }
        )
    return rows


def _stage_table(rows: list[dict[str, Any]], title: str) -> Table:
    table = Table(title=title, show_edge=False, pad_edge=False)
    for col in ("stage", "res", "mode", "batch", "epochs", "iterations", "seconds", "loss"):
        table.add_column(col, justify="right", no_wrap=True)
    for r in rows:
        table.add_row(
            str(r["index"]),
            str(r["resolution"]),
            "fade-in" if r["fade"] else "fixed",
            str(r["batch"]),
            str(r["epochs"]),
            str(r["iterations"]),
            "-" if r["seconds"] is None else f"{r['seconds']:.1f}",
            "-" if r["lastLoss"] is None else f"{r['lastLoss']:.4f}",
        )
    return table


@app.command("run")
def run(
    out_dir: Annotated[
        Path | None,
        typer.Option(
            "--out",
            file_okay=False,
            help="Folder for checkpoints, final model and run.json. Never inside the data folder. "
            "Required unless --remote (a remote run's files come back with `chasm train import`).",
        ),
    ] = None,
    dataset: Annotated[
        Variant,
        typer.Option(
            "--dataset", help="Dataset variant to train on.", envvar="CHASM_TRAIN_DATASET"
        ),
    ] = _DEFAULT_VARIANT,
    seed: Annotated[
        int | None,
        typer.Option("--seed", min=0, help="Fix the random seed (the paper did not). Recorded."),
    ] = None,
    resume: Annotated[
        bool, typer.Option("--resume", help="Continue the run in --out from its latest stage.")
    ] = False,
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=1, help="Train on only N usable days, evenly spread."),
    ] = None,
    max_resolution: Annotated[
        int,
        typer.Option(
            "--max-resolution",
            help="Stop growing at this resolution (8, 16, ... 512); lower values are for tests.",
        ),
    ] = 512,
    device: Annotated[
        Device,
        typer.Option("--device", help="Where to train.", envvar="CHASM_TRAIN_DEVICE"),
    ] = Device.auto,
    workers: Annotated[
        int, typer.Option("--workers", min=0, help="DataLoader worker processes (0 = in process).")
    ] = 0,
    keep_all_stages: Annotated[
        bool,
        typer.Option(
            "--keep-all-stages", help="Keep every stage's checkpoint, not only the latest."
        ),
    ] = False,
    legacy_lr: Annotated[
        bool,
        typer.Option(
            "--legacy-param-group-lr/--decayed-param-group-lr",
            help="The paper's code gave each fade-in's new blocks the undecayed learning rate "
            "(default); --decayed-param-group-lr gives them the decayed one.",
        ),
    ] = True,
    data_dir: DataDirOpt = Path("data"),
    extra_aia_dir: ExtraAiaOpt = None,
    cubes_dir: Annotated[
        Path,
        typer.Option(
            "--cubes-dir",
            file_okay=False,
            help="Cached input cubes (from `chasm prep sdo`); used for the days that have one.",
            envvar="CHASM_TRAIN_CUBES_DIR",
        ),
    ] = Path("processed_data/train_inputs/cubes"),
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Show stages, day counts and memory; read and write nothing. With --remote: "
            "the whole plan (upload, volume fit, worst-case cost, pod command) without "
            "contacting Runpod.",
        ),
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask before training.")] = False,
    remote: Annotated[
        bool,
        typer.Option(
            "--remote",
            help="Train on a Runpod GPU instead of this machine (needs --max-hours). Uploads "
            "only the files the run reads and chasm, launches a detached job that deletes its "
            "own pod, and prints its id; fetch the model with `chasm train import`.",
        ),
    ] = False,
    max_hours: Annotated[
        float | None,
        typer.Option(
            "--max-hours",
            min=0.01,
            help="With --remote: hard time limit enforced ON the pod (required). Smoke run: 0.5 "
            "with --limit 16 --max-resolution 64. The full schedule is estimated at 3-8 GPU-hours.",
            envvar="CHASM_GPU_MAX_HOURS",
        ),
    ] = None,
    gpu: Annotated[
        list[str] | None,
        typer.Option(
            "--gpu",
            "-g",
            help="With --remote: GPU type id (see `chasm runpod gpus`); repeatable. Default: "
            "the cheapest 24 GB class GPU in stock (RTX A5000, 4090, A40 ...).",
        ),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            help="With --remote: compute provider (default: $CHASM_PROVIDER, else runpod).",
            show_default=False,
        ),
    ] = None,
    volume_gb: Annotated[
        int | None,
        typer.Option(
            "--volume-gb",
            min=1,
            help="With --remote: the volume's size in GB for the fit check. A real launch asks "
            "the provider (this overrides it); --dry-run assumes 10 GB unless given.",
            envvar="CHASM_RUNPOD_VOLUME_GB",
        ),
    ] = None,
    wait_for_job: Annotated[
        bool,
        typer.Option(
            "--wait", help="With --remote: wait for the job; the exit code mirrors the job."
        ),
    ] = False,
    project: Annotated[
        Path | None,
        typer.Option(
            "--project",
            file_okay=False,
            help="With --remote: chasm source checkout to ship (default: found from here).",
        ),
    ] = None,
    json_out: JsonOpt = False,
) -> None:
    """Train CHASM-SWPC on the train split (January-October): 8 px up to 512 px.

    Faithful to the paper's recipe (progressive growing, Adam, loss re-weighting, flips); the
    seed is not fixed unless --seed is given, and the seed used is always recorded in run.json.
    Days with a raw 4096 px map or an unreadable file are skipped and listed, unless
    --extra-aia-dir supplies a converted file. Evaluate afterwards with `chasm train eval`.

    With --remote the same run happens on a Runpod GPU (one dataset per job), detached and
    capped by --max-hours; see the plan first (reads and contacts nothing remote):

    \b
    chasm train run --dataset 1112 --remote --max-hours 0.5 --limit 16 --max-resolution 64 \
      --dry-run                 # smoke run: look first, then drop --dry-run
    chasm job wait JOB && chasm train import JOB --out processed_data/train_runs/JOB
    """
    name = str(dataset.value)
    try:
        params = _make_params(max_resolution, seed, legacy_lr)
    except ValueError as exc:
        raise fail(str(exc), 2) from exc
    if remote:
        if out_dir is not None or resume or keep_all_stages or workers or device is not Device.auto:
            raise fail(
                "--out, --resume, --keep-all-stages, --workers and --device are for local runs; "
                "a remote run's files come back with `chasm train import JOB --out DIR`",
                2,
            )
        from chasm.commands import train_remote

        train_remote.run_remote(
            train_remote.RemoteRun(
                dataset=name,
                data_dir=data_dir,
                extra_aia=list(extra_aia_dir or []),
                limit=limit,
                max_resolution=params.max_resolution,
                seed=seed,
                legacy_lr=legacy_lr,
                gpus=gpu,
                max_hours=max_hours,
                yes=yes,
                dry_run=dry_run,
                wait_for_job=wait_for_job,
                project=project,
                provider=provider,
                volume_gb=volume_gb,
                json_out=json_out,
                stage_rows=lambda n_days: _stage_rows(params, n_days),
                stage_table=_stage_table,
            )
        )
        return
    if out_dir is None:
        raise fail("--out is required for a local run (or use --remote)", 2)
    guard_output("--out", out_dir, data_dir)
    guard_output("--cubes-dir", cubes_dir, data_dir)
    try:
        all_days = dates_mod.read_dates(dates_mod.dates_file(data_dir, name))
    except DataError as exc:
        raise fail(str(exc)) from exc
    train_days, _test = dates_mod.split_by_month(all_days)
    con = console_for(json_out, out)
    extra = list(extra_aia_dir or [])
    cubes = cubes_dir if cubes_dir.is_dir() else None

    try:
        from chasm.train import days as days_mod

        sdo = SdoDataset(data_dir, extra)
        scan = days_mod.scan_days(sdo, train_days, cubes_dir=cubes, limit=limit)
    except ImportError as exc:
        raise fail(f"Missing dependencies ({exc.name}). Run: uv sync --extra train") from exc
    if not scan.used:
        raise fail(f"No usable training day in {name} ({scan.counts()}). Try --extra-aia-dir.")

    rows = _stage_rows(params, len(scan.used))
    memory = days_mod.estimate_memory_bytes(len(scan.used), params.max_resolution)
    skipped_days = [
        {"date": s.date, "reason": s.reason, "detail": strip_control(s.detail)}
        for s in scan.skipped
    ]
    data: dict[str, Any] = {
        "dryRun": dry_run,
        "dataset": name,
        "dataDir": str(data_dir),
        "outDir": str(out_dir),
        "device": None,
        "maxResolution": params.max_resolution,
        "seed": seed,
        "seedFixed": seed is not None,
        "legacyParamGroupLr": legacy_lr,
        "days": {
            "candidates": scan.candidates if limit is None else len(scan.used) + len(scan.skipped),
            "used": len(scan.used),
            "skipped": len(scan.skipped),
            "skippedByReason": scan.counts(),
            "skippedDays": skipped_days,
        },
        "stages": rows,
        "estimatedMemoryBytes": memory,
        "resumedFromStage": None,
        "seconds": None,
        "finalModel": None,
        "runFile": None,
        "cubes": {"fromCache": 0, "fromFits": 0},
        "ok": True,
    }

    def describe() -> None:
        con.print(_stage_table(rows, f"{name} train split: {len(scan.used)} day(s)"))
        counts = scan.counts()
        con.print(
            f"Days: {len(scan.used)} used, {len(scan.skipped)} skipped "
            f"(raw {counts['raw']}, missing {counts['missing']}, "
            f"unreadable {counts['unreadable']}). "
            f"Estimated RAM for the cached data: {human_size(memory)}."
        )
        if scan.skipped:
            shown = ", ".join(s.date for s in scan.skipped[:5])
            more = f" and {len(scan.skipped) - 5} more" if len(scan.skipped) > 5 else ""
            con.print(f"Skipped: {shown}{more}. Raw days can be converted: chasm prep sdo --raw.")

    if dry_run:
        if json_out:
            emit_json(
                "train run", data, [f"chasm train run --dataset {name} --out {out_dir} --yes"]
            )
        else:
            describe()
            con.print("Dry run: nothing was written.")
        return

    if not json_out:
        describe()
    confirm_or_fail(
        f"Train {name} on {len(scan.used)} day(s) into {out_dir}?", yes, json_mode=json_out
    )
    try:
        from chasm.train import predict as predict_mod
        from chasm.train import trainer as trainer_mod
        from chasm.train.days import DayStore

        try:
            device_name = predict_mod.resolve_device(device.value)
        except ValueError as exc:
            raise fail(str(exc), 2) from exc
        store = DayStore(sdo, cubes)
        run_info: dict[str, Any] = {
            "dataset": name,
            "split": "train",
            "dataDir": str(data_dir),
            "extraAiaDirs": [str(p) for p in extra],
            "cubesDir": str(cubes) if cubes else None,
            "limit": limit,
            "days": {"candidates": data["days"]["candidates"], "scanSkipped": skipped_days},
        }
        runner = trainer_mod.Trainer(
            params,
            store,
            scan.used,
            out_dir,
            device=device_name,
            workers=workers,
            keep_all_stages=keep_all_stages,
            run_info=run_info,
        )
        with _TrainBar(con, len(scan.used)) as bar:
            runner.progress = bar.update
            try:
                result = runner.run(resume=resume)
            except trainer_mod.TrainingError as exc:
                raise fail(str(exc)) from exc
            except KeyboardInterrupt:
                raise fail(
                    f"Interrupted. Continue with: chasm train run --dataset {name} "
                    f"--out {out_dir} --resume"
                ) from None
    except ImportError as exc:
        extra_name = "ml" if exc.name == "torch" else "train"
        raise fail(f"Missing dependencies ({exc.name}). Run: uv sync --extra {extra_name}") from exc

    trained = {r.index: r for r in result.stages}
    for row in rows:
        rec = trained.get(row["index"])
        if rec is not None:
            row.update(
                iterations=rec.iterations,
                seconds=round(rec.seconds, 3),
                lastLoss=_num(rec.epoch_losses[-1]) if rec.epoch_losses else None,
            )
    skipped_now = skipped_days + [
        {"date": s.date, "reason": s.reason, "detail": strip_control(s.detail)}
        for s in runner.skipped
    ]
    counts_now = Counter(s["reason"] for s in skipped_now)
    data.update(
        device=device_name,
        seed=result.seed,
        seedFixed=result.seed_fixed,
        resumedFromStage=result.resumed_from,
        seconds=round(result.seconds, 3),
        finalModel=str(result.final_model),
        runFile=str(out_dir / trainer_mod.RUN_FILE),
        cubes={"fromCache": store.cubes_from_cache, "fromFits": store.cubes_from_fits},
    )
    data["days"].update(
        used=len(runner.days),
        skipped=len(skipped_now),
        skippedByReason={r: counts_now.get(r, 0) for r in ("raw", "missing", "unreadable")},
        skippedDays=skipped_now,
    )
    if json_out:
        emit_json(
            "train run", data, [f"chasm train eval --model {result.final_model} --dataset {name}"]
        )
        return
    con.print(_stage_table(rows, "Training finished"))
    con.print(
        f"[green]Done in {result.seconds:.0f} s[/green] (seed {result.seed}"
        f"{'' if result.seed_fixed else ', not fixed'}). Model: {result.final_model}\n"
        f"Next: chasm train eval --model {result.final_model} --dataset {name}"
    )


class _TrainBar:
    """The rich progress display of a run; `update` is the trainer's progress callback."""

    def __init__(self, con: Any, n_days: int) -> None:
        self._n_days = n_days
        self._progress = Progress(
            TextColumn("[bold]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("{task.fields[info]}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=con,
        )
        self._task = self._progress.add_task("reading days", total=n_days, info="")

    def __enter__(self) -> "_TrainBar":
        self._progress.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._progress.stop()

    def update(self, event: Any) -> None:
        task = self._task
        if event.kind == "warm":
            self._progress.advance(task)
        elif event.kind == "stage_start":
            stage = event.stage
            self._progress.update(
                task,
                description=f"{stage.resolution}px {'fade-in' if stage.fade else 'fixed'}",
                completed=0,
                total=event.epochs * event.iterations,
                info="",
            )
        elif event.kind == "iteration":
            self._progress.advance(task)
        elif event.kind == "epoch":
            self._progress.update(
                task, info=f"epoch {event.epoch}/{event.epochs} loss {event.loss:.4f}"
            )


def _register_import() -> None:
    """`train import` lives in train_remote.py; it is registered last so `--help` lists it after
    `run` (the order of src/CLI.md)."""
    from chasm.commands import train_remote

    app.command("import")(train_remote.import_model)


_register_import()
