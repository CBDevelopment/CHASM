"""Read a Runpod network volume over its S3-compatible API, with no pod running.

Runpod's S3 API is its own, not AWS: the bucket is the network volume id, the region is the
volume's datacenter id (as given), and the endpoint host is `s3api-<datacenter lowercased>`.
Credentials are *not* the Runpod API key: the access key is the account's user id
(`user_...`) and the secret is an S3 API key (`rps_...`), both from the Runpod console
(Credentials page, "S3 API keys" tab); there is no API to create them. The S3 API only exists in
some datacenters (see `config.S3_DATACENTERS`). Limits from https://docs.runpod.io/storage/s3-api:
PutObject is for files under 500 MB (larger files must be multipart, parts up to 500 MB),
DeleteObjects is unsupported, and listing very large folders can fail with "same next token
received twice" (retried once here).

Heavy: imports boto3 (the optional `gpu` extra), so import this module lazily from command code.
This module has no CLI concerns.
"""

import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    EndpointConnectionError,
    NoCredentialsError,
)

from chasm.compute.base import ComputeError, JobStatus, ProgressCallback
from chasm.compute.jobs import (
    JOBS_DIR,
    LOG_FILE,
    OUTPUT_DIR,
    STATUS_FILE,
    job_key,
    status_from_json,
)
from chasm.compute.paths import check_key

log = logging.getLogger(__name__)

CHUNK_SIZE = 1024 * 1024
MB = 1024 * 1024
# Runpod: PutObject only for files < 500 MB, multipart parts <= 500 MB. Switch to multipart well
# below that and use parts far under the cap.
MULTIPART_THRESHOLD = 64 * MB
MULTIPART_CHUNK = 64 * MB
MAX_PART_SIZE = 500 * MB
MAX_CONCURRENCY = 4
TAIL_CHUNK = 256 * 1024  # first window fetched when tailing a log; grows if too few lines

_MISSING_CODES = frozenset({"NoSuchKey", "404", "NotFound"})
_AUTH_CODES = frozenset(
    {"InvalidAccessKeyId", "SignatureDoesNotMatch", "AccessDenied", "403", "Forbidden"}
)

KEYS_HINT = (
    "Create an S3 API key in the Runpod console (Credentials > S3 API keys tab). The access key is "
    "your Runpod user id (user_...) and the secret is the S3 key (rps_...), not RUNPOD_API_KEY."
)


def make_s3_client(datacenter: str, access_key: str, secret_key: str) -> Any:
    """boto3 S3 client for the volumes of `datacenter` (e.g. `EU-RO-1`)."""
    return boto3.client(
        "s3",
        endpoint_url=f"https://s3api-{datacenter.lower()}.runpod.io/",  # host must be lowercase
        region_name=datacenter,  # region is the datacenter id as given
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(
            s3={"addressing_style": "path"},  # bucket is a path segment, not a subdomain
            retries={"max_attempts": 5, "mode": "standard"},
            connect_timeout=10,
            read_timeout=60,
        ),
    )


def _error_code(exc: ClientError) -> str:
    return str(exc.response.get("Error", {}).get("Code", ""))


def _is_missing(exc: ClientError) -> bool:
    return _error_code(exc) in _MISSING_CODES


@contextmanager
def _s3_errors(action: str, volume_id: str) -> Iterator[None]:
    """Translate botocore failures into `ComputeError` with a hint about the likely cause."""
    try:
        yield
    except NoCredentialsError as exc:
        raise ComputeError(f"No S3 credentials for the network volume. {KEYS_HINT}") from exc
    except ClientError as exc:
        code = _error_code(exc)
        message = exc.response.get("Error", {}).get("Message", "")
        if code in _AUTH_CODES:
            hint = f"S3 credentials were rejected. {KEYS_HINT}"
        elif code == "NoSuchBucket":
            hint = (
                f"No network volume {volume_id!r} at this endpoint. Check the volume id and that "
                "the datacenter matches the one the volume lives in."
            )
        else:
            hint = ""
        raise ComputeError(f"S3 error while {action}: {code} {message}. {hint}".strip()) from exc
    except EndpointConnectionError as exc:
        raise ComputeError(
            f"Could not reach the Runpod S3 endpoint while {action}. Check the datacenter id "
            f"and your network connection. ({exc})"
        ) from exc
    except BotoCoreError as exc:
        raise ComputeError(f"S3 request failed while {action}: {exc}") from exc


def _safe_local_path(root: Path, relative: str) -> Path:
    """`root / relative`, refusing anything that could escape `root` (e.g. `../` in a key)."""
    posix = PurePosixPath(relative)
    if (
        not relative
        or "\\" in relative
        or posix.is_absolute()
        or any(part in ("", ".", "..") for part in relative.split("/"))
        or (os.name == "nt" and ":" in relative)  # drive-relative / stream names on Windows
    ):
        raise ComputeError(f"Refusing unsafe artifact path {relative!r}")
    target = (root / Path(*posix.parts)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ComputeError(f"Refusing unsafe artifact path {relative!r}")
    return target


def transfer_config() -> TransferConfig:
    """boto3 transfer settings that respect Runpod's S3 limits (multipart parts <= 500 MB)."""
    return TransferConfig(
        multipart_threshold=MULTIPART_THRESHOLD,
        multipart_chunksize=MULTIPART_CHUNK,
        max_concurrency=MAX_CONCURRENCY,
        use_threads=True,
    )


@dataclass(frozen=True)
class UploadResult:
    uploaded: int = 0
    skipped: int = 0
    bytes_uploaded: int = 0
    bytes_skipped: int = 0

    @property
    def files(self) -> int:
        return self.uploaded + self.skipped

    @property
    def total_bytes(self) -> int:
        return self.bytes_uploaded + self.bytes_skipped


def _is_duplicate_token(exc: ComputeError) -> bool:
    return "next token" in str(exc).lower()


class VolumeStore:
    """Job files on one network volume. `client` comes from `make_s3_client` (or a fake)."""

    def __init__(self, client: Any, volume_id: str) -> None:
        self._s3 = client
        self.volume_id = volume_id

    # ---- low-level helpers -------------------------------------------------------------

    def _get_bytes(self, key: str) -> bytes | None:
        try:
            with _s3_errors(f"reading {key}", self.volume_id):
                body = self._s3.get_object(Bucket=self.volume_id, Key=key)["Body"]
                try:
                    data: bytes = body.read()
                finally:
                    body.close()
                return data
        except ComputeError as exc:
            if isinstance(exc.__cause__, ClientError) and _is_missing(exc.__cause__):
                return None
            raise

    def _object_size(self, key: str) -> int | None:
        try:
            with _s3_errors(f"checking {key}", self.volume_id):
                return int(self._s3.head_object(Bucket=self.volume_id, Key=key)["ContentLength"])
        except ComputeError as exc:
            if isinstance(exc.__cause__, ClientError) and _is_missing(exc.__cause__):
                return None
            raise

    def _list(self, prefix: str, *, delimiter: str | None = None) -> Iterator[dict[str, Any]]:
        """Yield every page of `list_objects_v2` for `prefix`, following continuation tokens.

        Runpod can answer a large listing with the token it was just sent ("same next token
        received twice"); the request is repeated once before giving up.
        """
        token: str | None = None
        retried = False
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.volume_id, "Prefix": prefix}
            if delimiter:
                kwargs["Delimiter"] = delimiter
            if token:
                kwargs["ContinuationToken"] = token
            try:
                with _s3_errors(f"listing {prefix!r}", self.volume_id):
                    page: dict[str, Any] = self._s3.list_objects_v2(**kwargs)
            except ComputeError as exc:
                if _is_duplicate_token(exc) and not retried:
                    retried = True
                    continue
                raise
            following = page.get("NextContinuationToken")
            if token is not None and following == token:  # the server sent our token back
                if retried:
                    raise ComputeError(
                        f"Listing {prefix!r} failed: the server returned the same next token "
                        "twice. Try again, or use a smaller folder."
                    )
                retried = True
                continue
            retried = False
            yield page
            token = following
            if not (page.get("IsTruncated") and token):
                return

    # ---- reads -------------------------------------------------------------------------

    def read_status(self, job_id: str) -> JobStatus | None:
        """The job's `status.json`, or None if the remote script hasn't written one yet."""
        body = self._get_bytes(job_key(job_id, STATUS_FILE))
        if body is None:
            return None
        return status_from_json(body.decode("utf-8", errors="replace"))

    def read_log(self, job_id: str, tail: int | None = None) -> str:
        """The job log ('' if none yet). With `tail`, only the last `tail` lines are fetched."""
        key = job_key(job_id, LOG_FILE)
        if tail is None:
            body = self._get_bytes(key)
            return "" if body is None else body.decode("utf-8", errors="replace")
        if tail < 1:
            return ""

        size = self._object_size(key)
        if not size:
            return ""
        chunk = TAIL_CHUNK
        while True:
            start = max(0, size - chunk)
            with _s3_errors(f"reading {key}", self.volume_id):
                resp = self._s3.get_object(
                    Bucket=self.volume_id, Key=key, Range=f"bytes={start}-{size - 1}"
                )
                try:
                    data: bytes = resp["Body"].read()
                finally:
                    resp["Body"].close()
            if "ContentRange" not in resp:
                start = 0  # server ignored the Range header and sent the whole file
            lines = data.decode("utf-8", errors="replace").splitlines()
            if start > 0:
                lines = lines[1:]  # the window usually begins mid-line
            if start == 0 or len(lines) >= tail:
                break
            chunk *= 4
        kept = lines[-tail:]
        return "\n".join(kept) + "\n" if kept else ""

    def list_job_ids(self) -> list[str]:
        """Ids of all jobs on the volume, newest first (ids sort by submission time)."""
        prefix = f"{JOBS_DIR}/"
        ids: set[str] = set()
        for page in self._list(prefix, delimiter="/"):
            for cp in page.get("CommonPrefixes", []):
                name = cp["Prefix"][len(prefix) :].strip("/")
                if name:
                    ids.add(name)
            for obj in page.get("Contents", []):  # fallback if Delimiter isn't honoured
                parts = obj["Key"][len(prefix) :].split("/")
                if len(parts) > 1 and parts[0]:
                    ids.add(parts[0])
        return sorted(ids, reverse=True)

    def list_artifacts(self, job_id: str) -> list[tuple[str, int]]:
        """`(object key, size in bytes)` for every file under the job's `outputs/`."""
        found: list[tuple[str, int]] = []
        for page in self._list(job_key(job_id, f"{OUTPUT_DIR}/")):
            for obj in page.get("Contents", []):
                if not obj["Key"].endswith("/"):  # skip directory placeholder objects
                    found.append((obj["Key"], int(obj["Size"])))
        return sorted(found)

    def list_objects(self, prefix: str = "") -> dict[str, int]:
        """Every file under `prefix` (the whole volume by default): key -> size in bytes."""
        found: dict[str, int] = {}
        for page in self._list(prefix):
            for obj in page.get("Contents", []):
                if not obj["Key"].endswith("/"):
                    found[str(obj["Key"])] = int(obj["Size"])
        return found

    # ---- download ----------------------------------------------------------------------

    def download_job(
        self, job_id: str, dest: Path, on_progress: ProgressCallback | None = None
    ) -> list[Path]:
        """Download `outputs/`, `status.json` and `log.txt` into `dest/<job_id>/`.

        Artifacts already present with the right size are skipped (their size is still
        reported to `on_progress`, so progress reaches the total). `status.json` and
        `log.txt` change while a job runs, so they are always refreshed. Files are written
        to `.part` and moved into place once complete.
        """
        root = dest / job_id
        base = job_key(job_id) + "/"
        work: list[tuple[str, int, bool]] = [  # (key, size, refresh)
            (key, size, False) for key, size in self.list_artifacts(job_id)
        ]
        for name in (STATUS_FILE, LOG_FILE):
            key = job_key(job_id, name)
            size = self._object_size(key)
            if size is not None:
                work.append((key, size, True))
        if not work:
            raise ComputeError(f"No files found for job {job_id!r} on volume {self.volume_id!r}")

        root.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for key, size, refresh in work:
            target = _safe_local_path(root, key[len(base) :])
            paths.append(target)
            if not refresh and target.is_file() and target.stat().st_size == size:
                if on_progress:
                    on_progress(size)
                continue
            self._download_file(key, size, target, on_progress)
        return paths

    # ---- upload ------------------------------------------------------------------------

    def exists(self, key: str) -> bool:
        return self._object_size(check_key(key)) is not None

    def upload_file(
        self,
        local: Path,
        key: str,
        *,
        force: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> str:
        """Upload `local` to `key`. Returns `"skipped"` if an object of the same size is already
        there (unless `force`), else `"uploaded"`. The size match is a cheap check, not a content
        hash: use `force=True` after editing a file in place without changing its size.

        Large files use multipart (see `transfer_config`). Raises `ComputeError` on S3 errors or
        if the stored size differs afterwards.
        """
        check_key(key)
        if not local.is_file():
            raise ComputeError(f"{local} is not a file")
        size = local.stat().st_size
        if not force and self._object_size(key) == size:
            if on_progress:
                on_progress(size)
            return "skipped"
        with _s3_errors(f"uploading {key}", self.volume_id):
            self._s3.upload_file(
                Filename=str(local),
                Bucket=self.volume_id,
                Key=key,
                Config=transfer_config(),
                Callback=on_progress,
            )
        stored = self._object_size(key)
        if stored != size:
            raise ComputeError(
                f"Upload of {key} looks incomplete: {stored} of {size} bytes stored (re-run)"
            )
        return "uploaded"

    def upload_dir(
        self,
        local_dir: Path,
        prefix: str,
        *,
        include: Callable[[Path], bool] | None = None,
        force: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> UploadResult:
        """Upload every file under `local_dir` (sorted) to `prefix/<relative path>`."""
        if not local_dir.is_dir():
            raise ComputeError(f"{local_dir} is not a directory")
        uploaded = skipped = bytes_up = bytes_skip = 0
        for path in sorted(p for p in local_dir.rglob("*") if p.is_file()):
            if include is not None and not include(path):
                continue
            key = f"{prefix.strip('/')}/{path.relative_to(local_dir).as_posix()}".lstrip("/")
            size = path.stat().st_size
            if self.upload_file(path, key, force=force, on_progress=on_progress) == "uploaded":
                uploaded += 1
                bytes_up += size
            else:
                skipped += 1
                bytes_skip += size
        return UploadResult(uploaded, skipped, bytes_up, bytes_skip)

    def _download_file(
        self, key: str, size: int, target: Path, on_progress: ProgressCallback | None
    ) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        part.unlink(missing_ok=True)
        written = 0
        with _s3_errors(f"downloading {key}", self.volume_id):
            body = self._s3.get_object(Bucket=self.volume_id, Key=key)["Body"]
            try:
                with part.open("wb") as fh:
                    for chunk in body.iter_chunks(CHUNK_SIZE):
                        fh.write(chunk)
                        written += len(chunk)
                        if on_progress:
                            on_progress(len(chunk))
            except BaseException:
                part.unlink(missing_ok=True)
                raise
            finally:
                body.close()
        if written != size:
            part.unlink(missing_ok=True)
            raise ComputeError(
                f"Incomplete download of {key}: got {written} of {size} bytes (re-run to retry)"
            )
        part.replace(target)
