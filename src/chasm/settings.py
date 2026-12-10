"""Read settings from a `.env` file into the process environment, safely.

This module only *reads*. Secrets are written ONLY by `chasm runpod setup` (via
`chasm.envfile`), ONLY into `./.env` (or `$CHASM_ENV_FILE`), ONLY after a validated hidden prompt
and a confirmation, never anywhere else, never printed. Rules for reading:

- Real environment variables always win; the file only fills in what is missing or empty.
- Only `CHASM_*`, `RUNPOD_*`, `GITHUB_TOKEN` and `HF_TOKEN` are applied. Anything else in the
  file (PATH, PYTHONPATH, LD_PRELOAD, ...) is ignored, so a `.env` can never change how
  programs run.
- `CHASM_HOME` and `CHASM_ENV_FILE` are never taken from a file: they decide where the audit log
  lives and which file is read, so only the real environment may set them.
- Values are never logged or returned; a malformed line is reported by number only.
"""

import logging
import os
import re
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

ENV_FILE_VAR = "CHASM_ENV_FILE"  # file to read instead of ./.env ("" disables reading)
ALLOWED_PREFIXES = ("CHASM_", "RUNPOD_")
ALLOWED_NAMES = frozenset({"GITHUB_TOKEN", "HF_TOKEN"})
REAL_ENV_ONLY = frozenset({"CHASM_HOME", ENV_FILE_VAR})

_LINE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_LINE_BREAK = re.compile(r"\r\n|\n|\r")
_DOUBLE_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "r": "\r"}


@dataclass(frozen=True)
class EnvLoad:
    """What `load_env_file` did. Holds names only, never values."""

    path: Path | None  # the file that was read, None if there was none
    names: tuple[str, ...] = ()  # applied to the environment
    shadowed: tuple[str, ...] = ()  # in the file, but a real environment variable won
    ignored: tuple[str, ...] = ()  # names that are not allowed to come from a file
    bad_lines: tuple[int, ...] = ()  # 1-based numbers of lines that were not KEY=value


def is_allowed(name: str) -> bool:
    """True if `name` may be set from a `.env` file."""
    if name in REAL_ENV_ONLY:
        return False
    return name.startswith(ALLOWED_PREFIXES) or name in ALLOWED_NAMES


def _parse_value(raw: str) -> str | None:
    """The value of one `KEY=<raw>` line, or None if it is malformed (e.g. an open quote)."""
    raw = raw.strip()
    if not raw:
        return ""
    quote = raw[0]
    if quote not in "\"'":
        # Unquoted: a `#` that follows whitespace starts a comment.
        match = re.search(r"\s#", raw)
        return (raw[: match.start()] if match else raw).strip()
    chars: list[str] = []
    i = 1
    while i < len(raw):
        ch = raw[i]
        if ch == quote:
            rest = raw[i + 1 :].strip()
            if rest and not rest.startswith("#"):
                return None  # text after the closing quote
            return "".join(chars)
        if quote == '"' and ch == "\\" and i + 1 < len(raw) and raw[i + 1] in _DOUBLE_ESCAPES:
            chars.append(_DOUBLE_ESCAPES[raw[i + 1]])
            i += 2
            continue
        chars.append(ch)
        i += 1
    return None  # the quote never closed


def parse_env_text(text: str) -> tuple[list[tuple[str, str]], list[int]]:
    """Parse `.env` text into ordered `(name, value)` pairs and the numbers of bad lines.

    Understands `KEY=value`, `export KEY=value`, `KEY = value`, quotes, `#` comments, blank lines,
    CRLF and a UTF-8 byte-order mark. Later lines for the same name win.
    """
    text = text.removeprefix("﻿")
    pairs: list[tuple[str, str]] = []
    bad: list[int] = []
    for number, line in enumerate(_LINE_BREAK.split(text), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE.match(stripped)
        value = _parse_value(match.group(2)) if match else None
        if match is None or value is None:
            bad.append(number)
            continue
        pairs.append((match.group(1), value))
    return pairs, bad


def env_file_path(env: MutableMapping[str, str] | None = None) -> Path | None:
    """The file to read: `$CHASM_ENV_FILE` if set (empty disables), else `./.env`."""
    env = os.environ if env is None else env
    configured = env.get(ENV_FILE_VAR)
    if configured is not None:
        return Path(configured) if configured.strip() else None
    return Path.cwd() / ".env"


def load_env_file(
    path: Path | str | None = None,
    *,
    override: bool = False,
    env: MutableMapping[str, str] | None = None,
) -> EnvLoad:
    """Apply the allowed settings from a `.env` file to `env` (default: `os.environ`).

    A missing file is normal and not an error. Returns which names were applied; never values.
    """
    env = os.environ if env is None else env
    target = Path(path) if path is not None else env_file_path(env)
    if target is None or not target.is_file():
        return EnvLoad(path=None)
    try:
        text = target.read_bytes().decode("utf-8", errors="replace")
    except OSError as exc:
        log.warning("Could not read %s: %s", target, type(exc).__name__)
        return EnvLoad(path=None)

    pairs, bad = parse_env_text(text)
    for number in bad:
        log.warning("%s: line %d is not NAME=value; ignored", target, number)

    final: dict[str, str] = {}
    for name, value in pairs:
        final[name] = value  # later lines win

    applied: list[str] = []
    shadowed: list[str] = []
    ignored: list[str] = []
    for name, value in final.items():
        if not is_allowed(name):
            ignored.append(name)
            log.debug(
                "ignored %s in %s (not a CHASM_*, RUNPOD_* or GITHUB_TOKEN setting)", name, target
            )
            continue
        if not value:
            continue  # an empty template line (as in .env.example) sets nothing
        if env.get(name) and not override:
            shadowed.append(name)
            continue
        env[name] = value
        applied.append(name)
    return EnvLoad(
        path=target,
        names=tuple(applied),
        shadowed=tuple(shadowed),
        ignored=tuple(ignored),
        bad_lines=tuple(bad),
    )
