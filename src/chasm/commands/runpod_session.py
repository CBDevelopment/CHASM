"""The terminal side of the `chasm runpod setup` wizard: questions, hidden prompts, saving.

Everything a person types or reads goes through here so the rules live once:

- Secrets are asked for with hidden input, registered for redaction the moment they are entered,
  and written to `.env` only through `chasm.envfile.write_env`, after a confirmation that
  `--yes` can never skip. Prompts and messages carry setting NAMES, never values.
- Non-secret questions have a default; `--yes` takes it without asking.
- Anything that came from Runpod is passed through `safe_text` before it is printed.
"""

import os
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import typer
from rich.console import Console

from chasm.envfile import EnvWriteError, add_to_gitignore, git_ignore_state, plan_changes, write_env
from chasm.secrets import SECRET_ENV_NAMES, register_secret
from chasm.ui import error, safe_text, warn


@dataclass
class Session:
    env_path: Path
    con: Console
    yes: bool = False
    open_urls: bool = True
    opener: Callable[[str], bool] = lambda url: False
    saved: list[str] = field(default_factory=list)  # names written to the file
    unsaved: list[str] = field(default_factory=list)  # in use for this run only

    # ---- talking ---------------------------------------------------------------------------

    def say(self, text: str = "", *, soft_wrap: bool = False) -> None:
        """Print our own text (may contain rich markup; never put remote text in it unescaped).

        `soft_wrap` keeps a command on one line so it can be copied.
        """
        self.con.print(text, highlight=False, soft_wrap=soft_wrap)

    def ask(self, prompt: str, default: bool = True, *, always: bool = False) -> bool:
        """A yes/no question. `--yes` answers the default, except when `always` (money, secrets)."""
        if self.yes and not always:
            self.say(f"{prompt} [dim]{'yes' if default else 'no'} (--yes)[/dim]")
            return default
        return typer.confirm(prompt, default=default)

    def text(self, prompt: str, default: str) -> str:
        if self.yes:
            self.say(f"{prompt} [dim]{safe_text(default)} (--yes)[/dim]")
            return default
        return str(typer.prompt(prompt, default=default)).strip()

    def secret(self, prompt: str) -> str:
        """Hidden input (nothing is echoed). Empty means 'skip'. Registered for redaction."""
        value = str(typer.prompt(prompt, default="", hide_input=True, show_default=False)).strip()
        register_secret(value)
        return value

    def open_page(self, url: str) -> None:
        """Offer to open `url` in the browser; with `--no-open` (or on failure) just show it."""
        self.say(f"  {url}")
        if not self.open_urls:
            return
        if self.ask("Open it in your browser now?", True):
            try:
                opened = self.opener(url)
            except Exception:  # a browser failing to start must not stop the wizard
                opened = False
            if not opened:
                self.say("[dim]Could not open a browser; use the address above.[/dim]")

    # ---- saving ----------------------------------------------------------------------------

    def adopt(self, values: Mapping[str, str]) -> None:
        """Use `values` for the rest of this run (the loader and redaction both see them)."""
        for name, value in values.items():
            os.environ[name] = value
            if name in SECRET_ENV_NAMES:
                register_secret(value)

    def save(self, values: Mapping[str, str]) -> bool:
        """Write `values` to `.env` after confirming. Returns True if they are in the file.

        Either way the values are used for the rest of this run; declining only means the next
        run will not have them.
        """
        self.adopt(values)
        path = self.env_path
        secrets = [n for n in values if n in SECRET_ENV_NAMES]
        try:
            existing = path.read_bytes().decode("utf-8", errors="replace") if path.is_file() else ""
        except OSError:
            existing = ""
        plan = plan_changes(existing, values)
        replace: set[str] = set()
        for name, change in plan.items():
            if change != "conflict":
                continue
            question = f"{name} is already set to a different value in {path.name}. Replace it?"
            # Default no. `--yes` replaces non-secret settings only, never a secret.
            if name not in SECRET_ENV_NAMES and self.yes:
                answer = True
            else:
                answer = typer.confirm(question, default=False)
            if answer:
                replace.add(name)
        todo = [n for n, c in plan.items() if c in ("add", "fill") or n in replace]
        if not todo:
            return True  # everything is already in the file (or the user kept the old values)
        names = ", ".join(todo)
        if not self.ask(f"Write {names} to {path}?", True, always=bool(secrets)):
            self._not_saved(todo, "not written")
            return False
        if any(n in SECRET_ENV_NAMES for n in todo) and not self._ignored_or_fixed(path):
            self._not_saved(todo, "secret not written")
            return False
        try:
            result = write_env(path, values, replace=replace)
        except EnvWriteError as exc:
            error(f"Could not write {path.name}: {exc}")
            self._not_saved(todo, "write failed")
            return False
        for message in result.warnings:
            warn(message)
        self.saved.extend(result.written)
        self.say(f"[green]Saved[/green] {', '.join(result.written)} to {safe_text(str(path))}")
        return True

    def _not_saved(self, names: Collection[str], why: str) -> None:
        self.unsaved.extend(names)
        self.say(
            f"[yellow]{why}:[/yellow] {', '.join(names)} will only be used for this run. "
            "Run `chasm runpod setup` again to save them."
        )

    def _ignored_or_fixed(self, path: Path) -> bool:
        """True once `path` is git-ignored (or git cannot tell). Offers to fix it otherwise."""
        if git_ignore_state(path) != "not_ignored":
            return True
        self.say(
            f"[yellow]{safe_text(path.name)} is not ignored by git[/yellow], so a key written to "
            "it could be committed by accident."
        )
        if not self.ask(f"Add {path.name} to .gitignore?", True, always=True):
            error("Not writing secrets into a file git does not ignore.")
            return False
        try:
            add_to_gitignore(path)
        except EnvWriteError as exc:
            error(f"Could not update .gitignore: {exc}")
            return False
        return True
