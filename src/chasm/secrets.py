"""Keep secrets out of everything the CLI prints.

`redact(text)` replaces the current value of every secret environment variable, any value passed
to `register_secret`, and anything shaped like a Runpod credential (`rps_...`, `user_...`,
`rpa_...`) or an `Authorization: Bearer ...` header with `***`. `chasm.ui` calls it on every error,
warning, remote text and JSON document, and `install_log_redaction` covers the logging handlers,
so even a boto3 or httpx error message that echoes a key cannot reach the terminal.

This module must stay a leaf (no chasm imports): `ui` and `logging` depend on it.
"""

import logging
import os
import re
from collections.abc import Mapping

SECRET_ENV_NAMES = (
    "RUNPOD_API_KEY",
    "CHASM_RUNPOD_S3_ACCESS_KEY",
    "CHASM_RUNPOD_S3_SECRET_KEY",
    "GITHUB_TOKEN",
    "HF_TOKEN",
)
MASK = "***"
MIN_SECRET_LENGTH = 6  # shorter values would mangle ordinary words if replaced everywhere

_registered: set[str] = set()

# Shapes of credentials that should never be printed, whether or not we know the exact value.
_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\brps_[A-Za-z0-9]{20,}"), MASK),
    (re.compile(r"\buser_[A-Za-z0-9]{20,}"), MASK),
    (re.compile(r"\brpa_[A-Za-z0-9]{20,}"), MASK),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"), MASK),
    (re.compile(r"\bhf_[A-Za-z0-9]{30,}"), MASK),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), rf"\1{MASK}"),
    # URL userinfo such as https://TOKEN@github.com/... or https://user:pass@host/...
    (re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)(?!\$)[^/\s:@]+(?::[^/\s@]*)?@"), rf"\1{MASK}@"),
)


def register_secret(value: str | None) -> None:
    """Treat `value` as a secret for the rest of the process (ignored if empty or too short)."""
    if value and len(value.strip()) >= MIN_SECRET_LENGTH:
        _registered.add(value.strip())


def known_secrets(env: Mapping[str, str] | None = None) -> list[str]:
    """Current secret values, longest first so a long secret is masked before any prefix of it."""
    env = os.environ if env is None else env
    values = {env.get(name, "").strip() for name in SECRET_ENV_NAMES} | _registered
    return sorted((v for v in values if len(v) >= MIN_SECRET_LENGTH), key=len, reverse=True)


def redact(text: str) -> str:
    """`text` with every known secret and credential-shaped token replaced by `***`."""
    for secret in known_secrets():
        text = text.replace(secret, MASK)
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class _RedactFilter(logging.Filter):
    """Rewrites a log record so neither its message nor its traceback carries a secret."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # a broken format string is not ours to fix here
            return True
        redacted = redact(message)
        if redacted != message:
            record.msg, record.args = redacted, None
        if record.exc_info and record.exc_info[0] is not None:
            rendered = logging.Formatter().formatException(record.exc_info)
            clean = redact(rendered)
            if clean != rendered:  # keep rich tracebacks unless they would leak
                record.exc_info, record.exc_text = None, clean
        elif record.exc_text:
            record.exc_text = redact(record.exc_text)
        return True


def install_log_redaction() -> None:
    """Add the redacting filter to every handler on the root logger (idempotent)."""
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, _RedactFilter) for f in handler.filters):
            handler.addFilter(_RedactFilter())
