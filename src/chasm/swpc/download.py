"""Download SWPC drawings with resume, then turn PDFs into JPGs (`pypdfium2`, the `swpc` extra).

Layout: `<out>/<year>/boul_neutl_fd_YYYYMMDD_HHMM.jpg`, like `data/drawings`. A PDF is rendered at
`PDF_SCALE` (the old scraper's value) and then deleted; with `convert=False` it is kept as a PDF.
"""

import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

from chasm.swpc.listing import Drawing, SwpcError, Throttle

log = logging.getLogger(__name__)

CHUNK_SIZE = 1024 * 1024
PDF_SCALE = 4  # render scale of the old scraper (72 dpi x 4)
_MAGIC = {"jpg": b"\xff\xd8", "pdf": b"%PDF"}

Status = Literal["downloaded", "skipped", "failed"]


@dataclass(frozen=True)
class DrawingResult:
    drawing: Drawing
    status: Status
    path: Path | None = None
    error: str | None = None


def target_path(out_dir: Path, drawing: Drawing, convert: bool = True) -> Path:
    """Where the finished file goes: always `.jpg` when converting, else the server's type."""
    ext = "jpg" if convert else drawing.ext
    return out_dir / str(drawing.year) / f"{drawing.stem}.{ext}"


def is_present(out_dir: Path, drawing: Drawing, convert: bool = True) -> bool:
    """True when the finished file already exists (a non-empty JPG; or with `convert=False`
    also a PDF)."""
    candidates = [target_path(out_dir, drawing, True)]
    if not convert:
        candidates.append(target_path(out_dir, drawing, False))
    return any(p.is_file() and p.stat().st_size > 0 for p in candidates)


def require_pdf_support() -> None:
    """Raise `SwpcError` with the install hint when `pypdfium2` is missing."""
    try:
        import pypdfium2  # noqa: F401
    except ImportError as exc:
        raise SwpcError("Missing dependency (pypdfium2). Run: uv sync --extra swpc") from exc


def convert_pdf(pdf: Path, jpg: Path, *, scale: float = PDF_SCALE) -> Path:
    """Render page 1 of `pdf` into `jpg` (atomic). The PDF is left alone."""
    require_pdf_support()
    import pypdfium2 as pdfium

    part = jpg.with_name(jpg.name + ".part")
    try:
        doc = pdfium.PdfDocument(str(pdf))
        try:
            image = doc[0].render(scale=scale).to_pil().convert("RGB")
        finally:
            doc.close()
        image.save(part, "JPEG")
        part.replace(jpg)
    except SwpcError:
        raise
    except Exception as exc:  # pypdfium2 raises its own PdfiumError types
        raise SwpcError(f"Cannot convert {pdf.name}: {type(exc).__name__}") from exc
    finally:
        part.unlink(missing_ok=True)
    return jpg


def _expected_size(resp: httpx.Response) -> int | None:
    """The full size the server announced, or None (no length, or the body is encoded)."""
    if resp.headers.get("content-encoding", "identity") != "identity":
        return None
    if resp.status_code == 206:
        total = resp.headers.get("content-range", "").rpartition("/")[2]
        return int(total) if total.isdigit() else None
    length = resp.headers.get("content-length", "")
    return int(length) if length.isdigit() else None


def fetch_file(
    client: httpx.Client,
    url: str,
    dest: Path,
    *,
    kind: str,
    throttle: Throttle | None = None,
    on_progress: Callable[[int], None] | None = None,
    _retry: bool = True,
) -> Path:
    """Download `url` to `dest` through `<dest>.part`, resuming with a Range request.

    Checks the announced size and that the bytes look like a `kind` file ("jpg" or "pdf") before
    moving the part into place, so an error page served with status 200 is never kept.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    if throttle is not None:
        throttle.wait()
    expected: int | None = None
    with client.stream("GET", url, headers=headers) as resp:
        if resp.status_code == 416 and offset and _retry:
            part.unlink(missing_ok=True)  # the partial no longer fits the file: start over
            return fetch_file(
                client,
                url,
                dest,
                kind=kind,
                throttle=throttle,
                on_progress=on_progress,
                _retry=False,
            )
        resp.raise_for_status()
        if offset and resp.status_code != 206:
            offset = 0
        expected = _expected_size(resp)
        with part.open("ab" if offset else "wb") as fh:
            for chunk in resp.iter_bytes(CHUNK_SIZE):
                fh.write(chunk)
                if on_progress:
                    on_progress(len(chunk))
    size = part.stat().st_size
    if expected is not None and size != expected:
        part.unlink()
        raise SwpcError(f"Incomplete download of {dest.name}: {size} of {expected} bytes")
    with part.open("rb") as fh:
        head = fh.read(len(_MAGIC[kind]))
    if head != _MAGIC[kind]:
        part.unlink()
        raise SwpcError(f"{dest.name} is not a {kind.upper()} file")
    part.replace(dest)
    return dest


def download_drawing(
    client: httpx.Client,
    drawing: Drawing,
    out_dir: Path,
    *,
    convert: bool = True,
    throttle: Throttle | None = None,
    on_progress: Callable[[int], None] | None = None,
) -> DrawingResult:
    """Fetch one drawing (skipping it if present); raises `SwpcError` or `httpx.HTTPError`."""
    final = target_path(out_dir, drawing, convert)
    if is_present(out_dir, drawing, convert):
        return DrawingResult(drawing, "skipped", final)
    if drawing.ext == "jpg":
        fetch_file(
            client, drawing.url, final, kind="jpg", throttle=throttle, on_progress=on_progress
        )
        return DrawingResult(drawing, "downloaded", final)
    pdf = target_path(out_dir, drawing, False)
    if not (pdf.is_file() and pdf.stat().st_size > 0):  # a kept PDF is converted without refetch
        fetch_file(client, drawing.url, pdf, kind="pdf", throttle=throttle, on_progress=on_progress)
    if not convert:
        return DrawingResult(drawing, "downloaded", pdf)
    convert_pdf(pdf, final)
    pdf.unlink(missing_ok=True)
    return DrawingResult(drawing, "downloaded", final)


def download_drawings(
    client: httpx.Client,
    drawings: Sequence[Drawing],
    out_dir: Path,
    *,
    convert: bool = True,
    throttle: Throttle | None = None,
    on_progress: Callable[[int], None] | None = None,
) -> Iterator[DrawingResult]:
    """Yield one result per drawing; a failing one never stops the others."""
    for drawing in drawings:
        try:
            yield download_drawing(
                client,
                drawing,
                out_dir,
                convert=convert,
                throttle=throttle,
                on_progress=on_progress,
            )
        except (SwpcError, httpx.HTTPError, OSError) as exc:
            log.warning("%s: %s", drawing.name, exc)
            yield DrawingResult(drawing, "failed", error=f"{type(exc).__name__}: {exc}")
