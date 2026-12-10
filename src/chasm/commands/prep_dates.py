"""`chasm prep dates`: derive the CHASM-SWPC date lists and check them against the shipped ones."""

from pathlib import Path
from typing import Annotated, Any

import typer
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from chasm.prep import dates as derive_dates
from chasm.prep.errors import PrepError
from chasm.ui import JsonOpt, console_for, emit_json, error, fail, guard_output, safe_text
from chasm.ui import out as _out

SHOWN = 12  # differing days listed per variant in the human report (all are in --json)

_COLUMNS = (
    ("Year", "year"),
    ("Annotated", "annotated"),
    ("No 8 maps", "missing_wavelength"),
    ("1407", "d1407"),
    ("Rejected", "removed_quality"),
    ("1112", "d1112"),
    ("Time-shifted", "removed_shift"),
    ("971", "d971"),
)


def _row(row: derive_dates.YearRow) -> dict[str, Any]:
    return {
        "year": row.year,
        "annotated": row.annotated,
        "missingWavelength": row.missing_wavelength,
        "d1407": row.d1407,
        "removedQuality": row.removed_quality,
        "d1112": row.d1112,
        "removedTimeShift": row.removed_shift,
        "d971": row.d971,
    }


def _funnel_table(rows: list[derive_dates.YearRow]) -> Table:
    table = Table(title="Funnel (days)")
    for title, _ in _COLUMNS:
        table.add_column(title, justify="left" if title == "Year" else "right")
    for row in rows:
        values = [str(getattr(row, attr)) for _, attr in _COLUMNS]
        table.add_row(*values, style="bold" if row.year == "all" else None)
    return table


def _comparison(c: derive_dates.Comparison, written: dict[str, Path]) -> dict[str, Any]:
    path = written.get(c.name)
    return {
        "name": c.name,
        "days": c.derived,
        "file": None if path is None else str(path.resolve()),
        "shipped": c.shipped,
        "identical": c.identical,
        "onlyDerived": list(c.only_derived),
        "onlyShipped": list(c.only_shipped),
        "notes": [{"date": d, "why": c.why[d]} for d in (*c.only_derived, *c.only_shipped)],
    }


def derive(
    data_dir: Annotated[
        Path,
        typer.Option(
            "--data-dir",
            "-d",
            file_okay=False,
            help="Data folder: aia/, tool_selections/ and the shipped chasm_swpc_*_dates.txt.",
            envvar="CHASM_TRAIN_DATA_DIR",
        ),
    ] = Path("data"),
    out: Annotated[
        Path,
        typer.Option("--out", "-o", file_okay=False, help="Where to write the three lists."),
    ] = Path("processed_data/dates"),
    selections: Annotated[
        Path | None,
        typer.Option(
            "--selections",
            "-s",
            file_okay=False,
            help="Tool-selection folder (default: DATA_DIR/tool_selections).",
            envvar="CHASM_PREP_SELECTIONS",
        ),
    ] = None,
    max_spread: Annotated[
        float,
        typer.Option(
            "--max-spread",
            min=0.0,
            help="Seconds the seven AIA maps of a day may differ before it counts as time-shifted.",
            envvar="CHASM_PREP_MAX_SPREAD",
        ),
    ] = derive_dates.DEFAULT_MAX_SPREAD,
    use_flag: Annotated[
        bool,
        typer.Option(
            "--use-flag",
            help="Reject days by the stored 'All Detected' flag (the first-pass rule) instead of "
            "comparing 'SAM Detected' with 'True CHs'.",
        ),
    ] = False,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Exit 1 when a derived list differs from the shipped one."),
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", "-n", help="Derive and compare, but write no files.")
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """Derive the 1407, 1112 and 971 day lists and compare them with the shipped files.

    Starts from the days that have a tool selection, then filters (each list contains the next):

    \b
    1407  all 8 SDO maps exist (AIA 94-335 and HMI 6173; a raw 4096 px file counts)
    1112  the annotators did not reject the day: Quality is Good and SAM found as many
          holes as the annotator counted. One flag removes the whole day.
    971   the seven AIA maps were taken together: their header DATE-OBS differ by at most
          --max-spread seconds (default 60). Days fetched again an hour later fail this.

    Prints the funnel per year, writes chasm_swpc_<n>_dates.txt to --out (atomically), and
    lists every day where a derived list differs from DATA_DIR/chasm_swpc_<n>_dates.txt with
    the reason. Differences are reported, not forced away; --strict turns them into exit 1.
    DATA_DIR is only read. Needs no extras. Takes about 20 s.

    \b
    chasm prep dates --data-dir data --dry-run
    chasm prep dates --data-dir data --out processed_data/dates --json
    """
    if not data_dir.is_dir():
        raise fail(f"{data_dir} is not a directory", 2)
    guard_output("--out", out, data_dir)

    con = console_for(json_out, _out)
    rule: derive_dates.Rule = "flag" if use_flag else "counts"
    progress = Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=con,
        transient=True,
    )
    tasks: dict[str, Any] = {}

    def on_progress(phase: str, done: int, total: int) -> None:
        if not tasks:
            progress.start()  # lazily, so a run that fails at once prints nothing to stdout
        if phase not in tasks:
            tasks[phase] = progress.add_task(phase, total=total)
        progress.update(tasks[phase], completed=done)

    try:
        try:
            result = derive_dates.survey(
                data_dir, selections, rule=rule, max_spread=max_spread, on_progress=on_progress
            )
        finally:
            if tasks:
                progress.stop()
        comparisons = derive_dates.compare(result, data_dir)
        written = {} if dry_run else derive_dates.write_lists(result, out)
    except (PrepError, OSError) as exc:
        raise fail(safe_text(str(exc)), 2 if isinstance(exc, PrepError) else 1) from exc

    rows = derive_dates.funnel(result)
    differs = [c for c in comparisons if c.identical is False]
    problems = result.problems
    data: dict[str, Any] = {
        "dryRun": dry_run,
        "dataDir": str(data_dir.resolve()),
        "outDir": str(out.resolve()),
        "rule": rule,
        "maxSpreadSeconds": max_spread,
        "years": [_row(r) for r in rows[:-1]],
        "total": _row(rows[-1]),
        "lists": [_comparison(c, written) for c in comparisons],
        "flagQuirks": result.quirks(),
        "problems": [{"date": d, "error": safe_text(e)} for d, e in problems.items()],
    }
    next_steps = ["chasm train check --dataset 1112"]
    if json_out:
        emit_json("prep dates", data, next_steps)
    else:
        con.print(_funnel_table(rows))
        _print_comparisons(con, comparisons, written, rule)
        for date, why in problems.items():
            error(f"problem: {date}: {safe_text(why)}")
    if problems:
        raise fail(f"{len(problems)} day(s) could not be classified; see the problems above.")
    if strict and differs:
        raise fail(f"{len(differs)} derived list(s) differ from the shipped ones (--strict).")


def _print_comparisons(
    con: Any, comparisons: list[derive_dates.Comparison], written: dict[str, Path], rule: str
) -> None:
    con.print(f"Rejection rule: {'stored All Detected flag' if rule == 'flag' else 'counts'}")
    for c in comparisons:
        where = f" -> {written[c.name]}" if c.name in written else ""
        if c.identical is None:
            con.print(f"{c.name}: {c.derived} days, no shipped file to compare{where}")
        elif c.identical:
            con.print(f"[green]{c.name}: {c.derived} days, identical to the shipped list[/]{where}")
        else:
            con.print(
                f"[yellow]{c.name}: {c.derived} days (shipped {c.shipped}): "
                f"{len(c.only_derived)} only derived, {len(c.only_shipped)} only shipped[/]{where}"
            )
            shown = [(d, "derived") for d in c.only_derived] + [
                (d, "shipped") for d in c.only_shipped
            ]
            for date, side in shown[:SHOWN]:
                con.print(f"  only {side}: {date}  {safe_text(c.why[date])}")
            if len(shown) > SHOWN:
                con.print(f"  ... and {len(shown) - SHOWN} more (see --json)")
