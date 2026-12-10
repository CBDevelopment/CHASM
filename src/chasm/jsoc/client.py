"""The JSOC connection: a small protocol the pipeline uses, and the `drms` adapter behind it.

`drms` (the `jsoc` extra) is imported only when a real client is built, so everything else here,
and every test, runs without it. JSOC refuses exports from an unregistered address: the e-mail
you registered at http://jsoc.stanford.edu/ajax/register_email.html comes from `--email` or
`CHASM_JSOC_EMAIL`. It is never stored, printed or logged (it is registered with
`chasm.secrets` as soon as it is known, so even a library error that echoes it is masked).
"""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from chasm.jsoc.plan import WCS_KEYS, JsocError
from chasm.secrets import register_secret

EMAIL_ENV = "CHASM_JSOC_EMAIL"
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


class JsocClient(Protocol):
    def query(self, dataset: str, keys: Sequence[str]) -> list[dict[str, Any]]:
        """The records of `dataset` with the given keys, as plain dicts (empty when none)."""
        ...

    def export_fits(self, dataset: str, dest_dir: Path) -> Path:
        """Export the (first) record of `dataset` and download its FITS file into `dest_dir`."""
        ...


def check_email(email: str | None) -> str:
    """The e-mail, stripped, or a `JsocError` that never repeats the value."""
    value = (email or "").strip()
    if not value:
        raise JsocError(
            f"JSOC export needs your registered e-mail: pass --email or set {EMAIL_ENV}"
        )
    if not _EMAIL.fullmatch(value):
        raise JsocError("the JSOC e-mail does not look like an e-mail address")
    register_secret(value)
    return value


def require_drms() -> Any:
    try:
        import drms
    except ImportError as exc:
        raise JsocError("Missing dependency (drms). Run: uv sync --extra jsoc") from exc
    return drms


class DrmsClient:
    """`JsocClient` over `drms.Client` (one shared client; its calls are thread-safe enough for
    the few workers the downloader uses, as in the old script)."""

    def __init__(self, email: str) -> None:
        self._client = require_drms().Client(email=email)

    def query(self, dataset: str, keys: Sequence[str]) -> list[dict[str, Any]]:
        try:
            frame = self._client.query(dataset, key=",".join(keys))
        except Exception as exc:  # drms raises its own and requests' errors
            raise JsocError(f"JSOC query failed: {type(exc).__name__}") from exc
        if frame is None or len(frame) == 0:
            return []
        records: list[dict[str, Any]] = frame.to_dict("records")
        return records

    def export_fits(self, dataset: str, dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        try:
            request = self._client.export(dataset, n=1)
            frame = request.download(str(dest_dir))
        except Exception as exc:
            raise JsocError(f"JSOC export failed: {type(exc).__name__}") from exc
        if frame is None or len(frame) == 0 or "download" not in frame.columns:
            raise JsocError("JSOC export returned no file")
        names = frame["download"].dropna().astype(str)
        if names.empty:
            raise JsocError("JSOC export returned no file")
        path = Path(names.iloc[0])
        return path if path.is_absolute() else dest_dir / path.name


def make_client(email: str | None) -> JsocClient:
    """A real JSOC client for a registered e-mail (validated, never echoed)."""
    return DrmsClient(check_email(email))


def metadata_of(record: Mapping[str, Any]) -> dict[str, Any]:
    """The header keys of a query record worth writing into the FITS (no T_REC, no blanks)."""
    return {k: record[k] for k in WCS_KEYS if k in record and valid_value(record[k])}


def valid_value(value: Any) -> bool:
    """False for what a FITS header cannot or should not hold: None, NaN, blanks, JSOC's MISSING."""
    if value is None:
        return False
    if isinstance(value, float) and value != value:
        return False
    return not (isinstance(value, str) and value.strip() in {"", ".", "MISSING", "nan", "-nan"})
