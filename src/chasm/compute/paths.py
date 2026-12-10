"""Path rules for objects on a network volume. Light: no boto3."""

from chasm.compute.base import ComputeError


def check_key(key: str) -> str:
    """Return `key` if it is a safe object key (relative, no `..`/`.`/empty parts, no backslash)."""
    if not key or key.endswith("/") or "\\" in key or key.startswith("/"):
        raise ComputeError(f"Refusing unsafe volume path {key!r}")
    if any(part in ("", ".", "..") for part in key.split("/")):
        raise ComputeError(f"Refusing unsafe volume path {key!r}")
    return key


def clean_prefix(prefix: str) -> str:
    """`"data/"` -> `"data"`. Raises `ComputeError` for an absolute path or `..` parts. The empty
    string (the volume root) is allowed."""
    text = prefix.strip()
    if text.startswith("/"):
        raise ComputeError(f"Refusing unsafe volume path {prefix!r}: use a relative path")
    trimmed = text.rstrip("/")
    if trimmed:
        check_key(trimmed)
    return trimmed
