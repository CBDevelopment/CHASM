"""The thin layer over `huggingface_hub`: list a repo's files and download some of them.

`Hub` is a protocol so tests use a fake and never touch the network. `make_hub` imports
`huggingface_hub` only when called, so a base install (without the `hf` extra) still starts.
The token is never handled here: `huggingface_hub` finds `HF_TOKEN` or the user's `hf auth login`
itself, and public repos need none.
"""

import fnmatch
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


def explain(action: str, repo_id: str, exc: Exception) -> str:
    """One readable line for a Hub failure, with the likely cause when the library tells us."""
    name = type(exc).__name__
    first = str(exc).strip().splitlines()[0] if str(exc).strip() else name
    if (
        name in {"RepositoryNotFoundError", "GatedRepoError", "EntryNotFoundError"}
        or "401" in first
    ):
        hint = (
            f"{repo_id} was not found or is private; check the name, or run `hf auth login` "
            "(or set HF_TOKEN) if the repository is private"
        )
        return f"Cannot {action} {repo_id}: {hint}."
    return f"Cannot {action} {repo_id}: {name}: {first}"


class HubError(Exception):
    """The Hub could not be reached, the repo is missing or private, or a download failed."""


class HubUnavailableError(HubError):
    """The `hf` extra (huggingface_hub) is not installed."""


@dataclass(frozen=True)
class HubFile:
    path: str  # relative to the repo root, forward slashes
    size: int


class Hub(Protocol):
    def list_files(self, repo_id: str, repo_type: str, revision: str | None) -> list[HubFile]: ...

    def download(
        self,
        repo_id: str,
        repo_type: str,
        revision: str | None,
        patterns: tuple[str, ...],
        out: Path,
    ) -> None: ...


def matching(files: Iterable[HubFile], patterns: Iterable[str]) -> list[HubFile]:
    """The files whose path matches any pattern (fnmatch, so `*` also crosses folders)."""
    patterns = tuple(patterns)
    return [f for f in files if any(fnmatch.fnmatchcase(f.path, p) for p in patterns)]


class HuggingFaceHub:
    """The real thing; every call turns `huggingface_hub` errors into `HubError`."""

    def __init__(self) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows: noisy, harmless
        try:
            import huggingface_hub
        except ImportError as exc:
            raise HubUnavailableError(
                "Hugging Face support is not installed: pip install 'chasm-2026[hf]'"
            ) from exc
        self._hf = huggingface_hub

    def list_files(self, repo_id: str, repo_type: str, revision: str | None) -> list[HubFile]:
        try:
            tree = self._hf.HfApi().list_repo_tree(
                repo_id, repo_type=repo_type, revision=revision, recursive=True
            )
            return [
                HubFile(item.path, int(item.size))
                for item in tree
                if isinstance(item, self._hf.hf_api.RepoFile)
            ]
        except Exception as exc:
            raise HubError(explain("list", repo_id, exc)) from exc

    def download(
        self,
        repo_id: str,
        repo_type: str,
        revision: str | None,
        patterns: tuple[str, ...],
        out: Path,
    ) -> None:
        try:
            self._hf.snapshot_download(
                repo_id,
                repo_type=repo_type,
                revision=revision,
                allow_patterns=list(patterns),
                local_dir=out,
            )
        except Exception as exc:
            raise HubError(explain("download", repo_id, exc)) from exc


def make_hub() -> Hub:
    return HuggingFaceHub()
