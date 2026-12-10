"""Append-only audit log and killswitch for commands that spend money or destroy things.

`chasm job submit` and `chasm job cancel` write a `pending` record *before* they call the
network and a second record with the same id afterwards, so a process killed mid-call leaves
a pending entry instead of silence. The log is day-bucketed JSONL under
`<CHASM_HOME>/state/audit/YYYY-MM-DD.jsonl` (default home `~/.chasm`).

Secrets never reach the log: env values are never recorded (keys only), and credentials in a
URL are redacted. If the log cannot be written, a launch must not happen: an unaudited spend
is exactly what this log exists to prevent (`AuditError`; the command fails closed).
"""

import json
import logging
import os
import re
import secrets
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chasm.compute.base import ComputeError
from chasm.compute.spec import JobSpec

log = logging.getLogger(__name__)

ENV_HOME = "CHASM_HOME"
ENV_DISABLE = "CHASM_GPU_DISABLE"
DISABLE_FILE = "DISABLE_GPU"
_TRUTHY = {"1", "true", "yes", "on"}

PHASES = ("pending", "launched", "created", "failed", "cancelled")


class AuditError(ComputeError):
    """The audit log could not be written."""


def home() -> Path:
    """Where chasm keeps its own state: `$CHASM_HOME`, default `~/.chasm`."""
    configured = os.environ.get(ENV_HOME, "").strip()
    return Path(configured) if configured else Path.home() / ".chasm"


def state_dir() -> Path:
    return home() / "state"


def audit_dir() -> Path:
    return state_dir() / "audit"


# ---- redaction -------------------------------------------------------------------------

_USERINFO = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*://)(?P<user>[^/\s@]+)@")
_VAR_REF = re.compile(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?")


def redact(text: str) -> str:
    """Hide credentials embedded in URLs (`https://ghp_x@host` -> `https://***@host`).

    A pure variable reference such as `https://${GITHUB_TOKEN}@host` is kept: it is expanded
    on the pod, so the log shows where the secret comes from and never what it is.
    """

    def _sub(match: re.Match[str]) -> str:
        user = match["user"]
        if _VAR_REF.fullmatch(user):
            return match.group(0)
        return f"{match['scheme']}***@"

    return _USERINFO.sub(_sub, text)


def scrub(value: Any) -> Any:
    """Redact every string inside a payload (a last line of defence, applied to all records)."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, Mapping):
        return {str(k): scrub(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [scrub(v) for v in value]
    return value


def submit_payload(
    spec: JobSpec,
    *,
    price_per_hour: tuple[float | None, float | None] = (None, None),
    worst_case_cost: float | None = None,
) -> dict[str, Any]:
    """What a `job submit` is about to do, safe to write to disk: env KEYS only, no values."""
    return {
        "name": spec.name,
        "command": list(spec.command),
        "gpuTypes": list(spec.gpu_types),
        "gpuCount": spec.gpu_count,
        "cloud": spec.cloud,
        "maxHours": spec.max_hours,
        "install": redact(spec.install) if spec.install else None,
        "envKeys": sorted(spec.env),
        "volumeId": spec.volume.id,
        "datacenter": spec.volume.datacenter,
        "pricePerHour": {"min": price_per_hour[0], "max": price_per_hour[1]},
        "worstCaseCost": worst_case_cost,
        "dryRun": False,
    }


# ---- the log ---------------------------------------------------------------------------


class AuditLog:
    """Two-phase, append-only JSONL log. Each record: id, ts, phase, command, plus payload."""

    def __init__(
        self,
        directory: Path | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._directory = directory
        self._clock = clock or (lambda: datetime.now(UTC))
        self._commands: dict[str, str] = {}

    @property
    def directory(self) -> Path:
        return self._directory or audit_dir()

    def path_for(self, moment: datetime) -> Path:
        return self.directory / f"{moment:%Y-%m-%d}.jsonl"

    def begin(self, command: str, payload: Mapping[str, Any] | None = None) -> str:
        """Write the `pending` record (flushed to disk) and return its id. Call before the call."""
        now = self._clock()
        record_id = f"{now:%Y%m%dT%H%M%S}-{secrets.token_hex(4)}"
        self._commands[record_id] = command
        self._append(record_id, now, "pending", command, payload)
        return record_id

    def finish(self, record_id: str, phase: str, payload: Mapping[str, Any] | None = None) -> None:
        """Append the outcome (`launched`, `created`, `failed`, `cancelled`) with the same id."""
        if phase not in PHASES or phase == "pending":
            raise ValueError(f"finish phase must be one of {PHASES[1:]}, got {phase!r}")
        command = self._commands.get(record_id, "")
        self._append(record_id, self._clock(), phase, command, payload)

    def _append(
        self,
        record_id: str,
        now: datetime,
        phase: str,
        command: str,
        payload: Mapping[str, Any] | None,
    ) -> None:
        body = scrub(dict(payload or {}))
        if "command" in body:  # the pod's argv; must not replace the CLI command name below
            body["argv"] = body.pop("command")
        record: dict[str, Any] = {
            "id": record_id,
            "ts": now.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "phase": phase,
            "command": command,
            **body,
        }
        line = json.dumps(record, ensure_ascii=True, sort_keys=False) + "\n"
        path = self.path_for(now.astimezone(UTC))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            _best_effort_chmod(path.parent, 0o700)
            new_file = not path.exists()
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            if new_file:
                _best_effort_chmod(path, 0o600)
        except OSError as exc:
            raise AuditError(f"Could not write the audit log at {path}: {exc}") from exc


def _best_effort_chmod(path: Path, mode: int) -> None:
    try:
        path.chmod(mode)
    except OSError:  # e.g. Windows, or a filesystem without permissions: not fatal
        log.debug("could not chmod %s", path)


# ---- killswitch ------------------------------------------------------------------------


def killswitch_reason() -> str | None:
    """Why spending is disabled right now (with how to lift it), or None when it is not.

    Triggered by `CHASM_GPU_DISABLE=1` (also true/yes/on) or a file `<CHASM_HOME>/DISABLE_GPU`.
    It stops `job submit` only; cancelling and reading never depend on it.
    """
    if os.environ.get(ENV_DISABLE, "").strip().lower() in _TRUTHY:
        return f"{ENV_DISABLE} is set. Unset it to allow launching GPU jobs again."
    flag = home() / DISABLE_FILE
    if flag.exists():
        return f"the killswitch file {flag} exists. Delete it to allow launching GPU jobs again."
    return None
