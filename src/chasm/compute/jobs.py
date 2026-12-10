"""On-volume job layout and status file format, shared by the remote script and the readers.

    <volume>/jobs/<job_id>/status.json   written by the remote script as the job progresses
    <volume>/jobs/<job_id>/log.txt       combined stdout/stderr of the job
    <volume>/jobs/<job_id>/outputs/      artifacts; the job gets this path as $CHASM_JOB_OUTPUT

`status.json` is a flat JSON object:
    {"job_id": str, "state": "running"|"succeeded"|"failed", "command": str,
     "exit_code": int|null, "started_at": ISO-8601 UTC, "finished_at": ISO-8601 UTC|null,
     "detail": str|null, "phase": "install"|"run", "max_hours": float|null}

`phase` says which stage the job was in when it last wrote the file: `install` while the
bootstrap installs requirements, `run` once the command itself is going. On a failure it tells
"the install failed" apart from "the command failed".
"""

import json
import re
import secrets
from datetime import UTC, datetime
from typing import Any

from chasm.compute.base import ComputeError, JobState, JobStatus

JOBS_DIR = "jobs"
STATUS_FILE = "status.json"
LOG_FILE = "log.txt"
OUTPUT_DIR = "outputs"


JOB_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def valid_job_id(job_id: str) -> bool:
    """A job id that is safe to put in a path or a command (no separators, no `..`)."""
    return bool(JOB_ID_RE.fullmatch(job_id)) and ".." not in job_id


def new_job_id(name: str, now: datetime | None = None) -> str:
    """`sam` -> `20261209-0142-sam-a1b2c3`: sortable, unique, safe in paths and pod names."""
    now = now or datetime.now(UTC)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "job"
    return f"{now:%Y%m%d-%H%M}-{slug[:24]}-{secrets.token_hex(3)}"


def job_key(job_id: str, filename: str = "") -> str:
    """Path of a job's file relative to the volume root, e.g. `jobs/<id>/status.json`."""
    base = f"{JOBS_DIR}/{job_id}"
    return f"{base}/{filename}" if filename else base


def _parse_time(value: object) -> datetime | None:
    return datetime.fromisoformat(value) if isinstance(value, str) and value else None


def status_from_json(text: str, *, machine_id: str | None = None) -> JobStatus:
    """Parse a `status.json` body. Raises `ComputeError` on malformed content."""
    try:
        data: dict[str, Any] = json.loads(text)
        return JobStatus(
            job_id=str(data["job_id"]),
            state=JobState(data["state"]),
            exit_code=data.get("exit_code"),
            started_at=_parse_time(data.get("started_at")),
            finished_at=_parse_time(data.get("finished_at")),
            machine_id=machine_id,
            detail=data.get("detail"),
            phase=data.get("phase"),
            max_hours=data.get("max_hours"),
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise ComputeError(f"Malformed {STATUS_FILE}: {exc}") from exc
