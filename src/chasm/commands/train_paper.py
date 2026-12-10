"""The authors'-style extras of `chasm train eval`: the per-metric search, the per-image CSV and
the LaTeX table. Builds the JSON parts and prints them; the maths is in `chasm.train.paper`."""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rich.table import Table

from chasm.train import metrics, paper
from chasm.train.evaluate import Skipped


def _num(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def search_data(
    months: Sequence[int],
    days: Sequence[str],
    skipped: Sequence[Skipped],
    n_candidates: int,
    floor: float,
    found: dict[str, paper.PaperResult],
) -> dict[str, Any]:
    return {
        "months": list(months),
        "days": len(days),
        "skippedDays": len(skipped),
        "candidates": n_candidates,
        "floor": floor,
        "regions": {
            region: {
                "candidates": result.candidates,
                "metrics": {
                    m: {
                        "threshold": b.threshold,
                        "score": b.score,
                        "tp": b.tp,
                        "fp": b.fp,
                        "fn": b.fn,
                        "tn": b.tn,
                    }
                    for m, b in result.best.items()
                },
            }
            for region, result in found.items()
        },
    }


def report_threshold(entries: Sequence[tuple[str, float]]) -> tuple[str, float]:
    """The threshold of the per-image rows: optimized, else the IoU-best search, else fixed."""
    for kind, value in entries:
        if kind == "optimized":
            return "optimized", value
    for kind, value in entries:
        if kind == "search-iou":
            return "searched-iou", value
    return "fixed", entries[0][1]


def write_per_image(
    table: paper.ImageTable,
    kind: str,
    csv_path: Path | None,
    latex_path: Path | None,
    *,
    label: str,
) -> dict[str, Any]:
    """Write the CSV (and its summary CSV) and the LaTeX table; returns the `perImage` data."""
    days, summary = paper.summarize(table.rows)
    if csv_path is not None:
        paper.write_csv(csv_path, table.rows)
        paper.write_summary_csv(csv_path.with_suffix(".summary.csv"), label, summary)
    if latex_path is not None:
        paper.write_latex(latex_path, label, summary)
    cols = (
        f"{metrics.OLD_BAND.start}:{metrics.OLD_BAND.stop}"
        if table.band_mask is not None
        else "header"
    )
    return {
        "csv": str(csv_path) if csv_path is not None else None,
        "threshold": table.threshold,
        "thresholdKind": kind,
        "bandColumns": cols,
        "rows": len(table.rows),
        "summaryMonths": list(paper.SUMMARY_MONTHS),
        "summaryDays": days,
        "summary": {r: {k: _num(v) for k, v in m.items()} for r, m in summary.items()},
        "latex": str(latex_path) if latex_path is not None else None,
    }


def print_extras(con: Any, data: dict[str, Any]) -> None:
    search = data.get("search")
    if search:
        months = ",".join(str(m) for m in search["months"])
        for region, entry in search["regions"].items():
            t = Table(
                title=f"search, {region}: {search['days']} day(s) of months {months}, "
                f"{entry['candidates']} candidates from outputs >= {search['floor']:g}",
                show_edge=False,
                pad_edge=False,
            )
            for col in ("metric", "threshold", "score", "TP", "FP", "FN", "TN"):
                t.add_column(col, justify="left" if col == "metric" else "right", no_wrap=True)
            for m, b in entry["metrics"].items():
                t.add_row(
                    m.upper() if m != "accuracy" else "ACC",
                    f"{b['threshold']:.4f}",
                    f"{b['score']:.4f}",
                    str(b["tp"]),
                    str(b["fp"]),
                    str(b["fn"]),
                    str(b["tn"]),
                )
            con.print(t)
    per = data.get("perImage")
    if per:
        con.print(
            f"Per-image rows: {per['rows']} day(s) at threshold {per['threshold']:.4f} "
            f"({per['thresholdKind']}, band columns {per['bandColumns']})"
            + (f", written to {per['csv']}" if per["csv"] else "")
            + (f"; LaTeX table {per['latex']}" if per["latex"] else "")
            + "."
        )
        con.print(f"Mean over {per['summaryDays']} day(s) of months 11,12:")
        for region, m in per["summary"].items():
            shown = "  ".join(f"{k} {'-' if v is None else f'{v:.3f}'}" for k, v in m.items())
            con.print(f"  {region}: {shown}")
