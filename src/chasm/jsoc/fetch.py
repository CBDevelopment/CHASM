"""Download one (day, channel) from JSOC and make the 512 px map; run many in parallel.

Per item: (1) one metadata query, from which the record closest to the requested time is chosen
and checked against the tolerance; (2) export + download of the full-size FITS; (3) the header
keys the export lacks are written into it; (4) `chasm.prep.raw.convert_file` makes the 512 px
map, so a downloaded map is exactly what `chasm prep sdo --raw` makes from the same file; (5) the
full-size file is deleted unless `keep_full`. Re-running skips maps that exist.

Heavy imports (astropy, sunpy) are inside functions: this module imports without the `jsoc` extra.
"""

import logging
import shutil
import warnings
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from chasm.jsoc.client import JsocClient, metadata_of, valid_value
from chasm.jsoc.plan import QUERY_KEYS, Item, JsocError, pick_record

log = logging.getLogger(__name__)

Status = Literal["done", "skipped", "unavailable", "failed"]
FULL_DIR = "full"  # OUT/full/aia/<year>/<wavelength>/<day>.fits with --keep-full
WORK_DIR = ".jsoc-work"  # scratch for exports, removed after each item
Converter = Callable[[Path, Path], Path]


@dataclass(frozen=True)
class ItemResult:
    day: str
    wavelength: int
    status: Status
    error: str | None = None
    offset_minutes: float | None = None  # |T_REC - requested time| of the chosen record


def require_conversion_stack() -> None:
    """Raise `JsocError` with the install hint unless sunpy and astropy can be imported."""
    try:
        import astropy.io.fits  # noqa: F401
        import sunpy.map  # noqa: F401
    except ImportError as exc:
        raise JsocError(f"Missing dependency ({exc.name}). Run: uv sync --extra jsoc") from exc


def default_converter(src: Path, dst: Path) -> Path:
    """The same conversion as `chasm prep sdo --raw` (no calibration)."""
    from chasm.prep import raw

    return raw.convert_file(src, dst)


def full_path(out_dir: Path, item: Item) -> Path:
    """Where `--keep-full` keeps the original: the same layout under `OUT/full`."""
    return out_dir / FULL_DIR / item.output.relative_to(out_dir)


def inject_header(path: Path, metadata: dict[str, object]) -> None:
    """Write `metadata` into the image HDU's header (JSOC's export lacks the WCS keys)."""
    from astropy.io import fits

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(path, mode="update", output_verify="silentfix") as hdus:
            target = next((h for h in hdus if getattr(h, "data", None) is not None), None)
            if target is None:
                raise JsocError(f"{path.name}: no image data")
            for key, value in metadata.items():
                if not valid_value(value):
                    continue
                item = value.item() if hasattr(value, "item") else value
                try:
                    target.header[key] = item
                except (ValueError, TypeError, KeyError):
                    log.debug("could not write header key %s", key)


def process_item(
    client: JsocClient,
    item: Item,
    out_dir: Path,
    *,
    tolerance: float,
    keep_full: bool = False,
    force: bool = False,
    convert: Converter = default_converter,
) -> ItemResult:
    """Fetch and convert one map. Never raises for an expected failure: returns the status."""
    if item.output.is_file() and not force:
        return ItemResult(item.day, item.wavelength, "skipped")
    kept = full_path(out_dir, item)
    work = out_dir / WORK_DIR / f"{item.wavelength}-{item.day}"
    offset: float | None = None
    try:
        if keep_full and kept.is_file() and not force:
            source = kept  # already downloaded: only convert
        else:
            records = client.query(item.query, QUERY_KEYS)
            record, offset = pick_record(records, item.when, tolerance)
            if record is None:
                why = "no record" if offset is None else f"closest record is {offset:.1f} min away"
                return ItemResult(
                    item.day,
                    item.wavelength,
                    "unavailable",
                    f"{why} (tolerance {tolerance:g} min)",
                    offset,
                )
            exported = client.export_fits(item.query, work)
            inject_header(exported, metadata_of(record))
            source = kept if keep_full else work / "full.fits"
            source.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(exported, source)
        convert(source, item.output)
        return ItemResult(item.day, item.wavelength, "done", offset_minutes=offset)
    except Exception as exc:  # per-item boundary: one bad map never stops the batch
        log.warning("%s %s: %s", item.day, item.wavelength, type(exc).__name__)
        return ItemResult(
            item.day, item.wavelength, "failed", f"{type(exc).__name__}: {exc}", offset
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_items(
    client: JsocClient,
    items: Sequence[Item],
    out_dir: Path,
    *,
    tolerance: float,
    workers: int = 4,
    keep_full: bool = False,
    force: bool = False,
    convert: Converter | None = None,
) -> Iterator[ItemResult]:
    """Yield results as items finish. `workers == 1` runs in this thread."""

    convert = convert or default_converter  # looked up now, so a test can replace it

    def one(item: Item) -> ItemResult:
        return process_item(
            client,
            item,
            out_dir,
            tolerance=tolerance,
            keep_full=keep_full,
            force=force,
            convert=convert,
        )

    try:
        if workers <= 1:
            for item in items:
                yield one(item)
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(one, item) for item in items]
            try:
                for future in as_completed(futures):
                    yield future.result()
            finally:
                for future in futures:
                    future.cancel()
    finally:
        work_root = out_dir / WORK_DIR
        if work_root.is_dir() and not any(work_root.iterdir()):
            work_root.rmdir()
