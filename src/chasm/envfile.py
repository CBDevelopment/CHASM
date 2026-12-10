"""Write settings into the user's `.env`, as carefully as `settings.py` reads it.

This is the ONLY place chasm writes secrets, and only `chasm runpod setup` calls it, after a
validated hidden prompt and a confirmation. The rules:

- Only `./.env` (or `$CHASM_ENV_FILE`) is ever written, and only names the loader accepts.
- Only MISSING keys are appended. A key that is present with an empty value (a line copied from
  `.env.example`) is filled in place. A key with a different value is left alone unless the caller
  names it in `replace`; then just that one line is rewritten. Nothing is reordered or removed.
- The file's newline style (CRLF or LF) and `KEY = value` spacing are kept for new lines.
- A secret is never written unless the file is git-ignored (when the folder is a git checkout).
- The write is atomic (`.part`, then replace) and a new file is created owner-only (0o600, best
  effort: Windows does not honour POSIX modes, so a file there is only as private as the folder).
- Names and counts are returned, never values. Errors never contain a value.
"""

import contextlib
import os
import re
import subprocess
from collections.abc import Collection, Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from chasm.secrets import SECRET_ENV_NAMES, register_secret
from chasm.settings import is_allowed, parse_env_text

Change = Literal["add", "fill", "same", "conflict"]
IgnoreState = Literal["ignored", "not_ignored", "no_git"]

_ASSIGN = re.compile(
    r"^(?P<lead>[ \t]*(?:export[ \t]+)?)(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?P<eq>[ \t]*=[ \t]*)"
)
_NEEDS_QUOTES = re.compile(r"""[\s#"'\\]""")
_FORBIDDEN = re.compile(r"[\x00-\x1f\x7f]")


class EnvWriteError(Exception):
    """The write was refused or failed. The message never contains a value."""


@dataclass(frozen=True)
class WriteResult:
    path: Path
    added: tuple[str, ...] = ()  # new lines appended (or empty lines filled in)
    replaced: tuple[str, ...] = ()  # existing lines rewritten (the caller asked for it)
    unchanged: tuple[str, ...] = ()  # already had exactly this value
    kept: tuple[str, ...] = ()  # present with a different value; left alone
    created: bool = False
    warnings: tuple[str, ...] = field(default=())

    @property
    def written(self) -> tuple[str, ...]:
        return self.added + self.replaced


def quote_value(value: str) -> str:
    """`value` as it should appear after `NAME=` (quoted only when it has to be)."""
    if _FORBIDDEN.search(value):
        raise EnvWriteError("a value contains a control character or newline")
    if value and not _NEEDS_QUOTES.search(value):
        return value
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _newline(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def _equals_style(text: str) -> str:
    """The text between name and value on the first assignment (`=` by default)."""
    for line in re.split(r"\r\n|\n|\r", text):
        match = _ASSIGN.match(line)
        if match:
            return match.group("eq")
    return "="


def _split_lines(text: str) -> list[str]:
    """Lines with their endings kept, so joining restores the file byte for byte."""
    return re.findall(r"[^\r\n]*(?:\r\n|\n|\r)|[^\r\n]+", text)


def _ending(line: str) -> str:
    return line[len(line.rstrip("\r\n")) :]


def plan_changes(text: str, values: Mapping[str, str]) -> dict[str, Change]:
    """What writing `values` into a file with this `text` would do, per name."""
    current = dict(parse_env_text(text)[0])  # later lines win, as in the loader
    plan: dict[str, Change] = {}
    for name, value in values.items():
        if name not in current:
            plan[name] = "add"
        elif current[name] == value:
            plan[name] = "same"
        elif current[name] == "":
            plan[name] = "fill"
        else:
            plan[name] = "conflict"
    return plan


def merge_env(text: str, values: Mapping[str, str], replace: Collection[str] = ()) -> str:
    """The new file text: missing keys appended, empty ones filled, `replace`d ones rewritten."""
    plan = plan_changes(text, values)
    newline = _newline(text)
    equals = _equals_style(text)
    lines = _split_lines(text)
    appended: list[str] = []
    for name, value in values.items():
        change = plan[name]
        rendered = quote_value(value)
        if change == "add":
            appended.append(f"{name}{equals}{rendered}")
        elif change == "fill" or (change == "conflict" and name in replace):
            index = _last_assignment(lines, name)
            match = _ASSIGN.match(lines[index])
            assert match is not None
            lead, eq = match.group("lead"), match.group("eq")
            lines[index] = f"{lead}{name}{eq}{rendered}{_ending(lines[index])}"
    body = "".join(lines)
    if appended:
        if body and not body.endswith(("\n", "\r")):
            body += newline
        body += "".join(line + newline for line in appended)
    return body


def _last_assignment(lines: list[str], name: str) -> int:
    for index in range(len(lines) - 1, -1, -1):
        match = _ASSIGN.match(lines[index])
        if match and match.group("name") == name and not lines[index].lstrip().startswith("#"):
            return index
    raise EnvWriteError(f"could not find the line for {name}")  # unreachable: plan said it exists


# ---- git ----------------------------------------------------------------------------------------


def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[bytes] | None:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None


def git_ignore_state(path: Path) -> IgnoreState:
    """Is `path` git-ignored? `no_git` when git is missing or the folder is not a checkout."""
    folder = path.resolve().parent
    if not folder.is_dir():
        return "no_git"
    done = _git(["check-ignore", "-q", "--", path.name], folder)
    if done is None:
        return "no_git"
    if done.returncode == 0:
        return "ignored"
    if done.returncode == 1:
        return "not_ignored"
    return "no_git"  # 128: not a repository (or git failed): nothing to protect against


def add_to_gitignore(path: Path) -> Path:
    """Append `path` (as an anchored pattern) to the .gitignore at its repository root."""
    folder = path.resolve().parent
    top = _git(["rev-parse", "--show-toplevel"], folder)
    if top is None or top.returncode != 0:
        raise EnvWriteError("this folder is not inside a git checkout")
    root = Path(top.stdout.decode("utf-8", errors="replace").strip())
    try:
        pattern = "/" + path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise EnvWriteError("the file is outside the git checkout") from exc
    ignore = root / ".gitignore"
    existing = ignore.read_bytes().decode("utf-8", errors="replace") if ignore.is_file() else ""
    newline = _newline(existing)
    prefix = "" if not existing or existing.endswith(("\n", "\r")) else newline
    try:
        with ignore.open("ab") as handle:
            handle.write((prefix + pattern + newline).encode("utf-8"))
    except OSError as exc:
        raise EnvWriteError(f"could not update .gitignore ({type(exc).__name__})") from None
    return ignore


# ---- writing ------------------------------------------------------------------------------------


def _atomic_write(path: Path, data: bytes) -> bool:
    """Write `data` to `path` via `<name>.part`. Returns True if the file was newly created."""
    existed = path.is_file()
    part = path.with_name(path.name + ".part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        part.unlink(missing_ok=True)
        fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        if existed:
            with contextlib.suppress(OSError):  # keep the user's own permissions
                part.chmod(path.stat().st_mode & 0o777)
        part.replace(path)
    except OSError as exc:
        part.unlink(missing_ok=True)
        raise EnvWriteError(f"could not write {path} ({type(exc).__name__})") from None
    return not existed


def write_env(
    path: Path,
    values: Mapping[str, str],
    *,
    replace: Collection[str] = (),
    env: MutableMapping[str, str] | None = None,
) -> WriteResult:
    """Write `values` into the `.env` at `path` (see the module docstring for the rules).

    Applies every value that now holds (written or already identical) to `env` (default
    `os.environ`) and registers secrets for redaction, so the rest of the run sees them.
    """
    target_env = os.environ if env is None else env
    for name in values:
        if not is_allowed(name):
            raise EnvWriteError(f"{name} is not a setting chasm reads from a .env file")
    for value in values.values():
        quote_value(value)  # rejects control characters before anything is touched
    secret_names = [n for n in values if n in SECRET_ENV_NAMES]
    for name in secret_names:
        register_secret(values[name])

    warnings: list[str] = []
    if secret_names:
        state = git_ignore_state(path)
        if state == "not_ignored":
            raise EnvWriteError(
                f"{path.name} is not git-ignored, so a secret could be committed by accident. "
                f"Add `{path.name}` to .gitignore first."
            )
        if state == "no_git":
            warnings.append(
                "git is not available or this is not a git checkout: could not confirm that "
                f"{path.name} is ignored. Never commit it."
            )

    text = path.read_bytes().decode("utf-8", errors="surrogateescape") if path.is_file() else ""
    plan = plan_changes(text, values)
    replaced = tuple(n for n, c in plan.items() if c == "conflict" and n in replace)
    kept = tuple(n for n, c in plan.items() if c == "conflict" and n not in replace)
    added = tuple(n for n, c in plan.items() if c in ("add", "fill"))
    unchanged = tuple(n for n, c in plan.items() if c == "same")
    created = False
    if added or replaced:
        merged = merge_env(text, values, replace)
        created = _atomic_write(path, merged.encode("utf-8", errors="surrogateescape"))
    for name in (*added, *replaced, *unchanged):
        target_env[name] = values[name]
    return WriteResult(
        path=path,
        added=added,
        replaced=replaced,
        unchanged=unchanged,
        kept=kept,
        created=created,
        warnings=tuple(warnings),
    )
