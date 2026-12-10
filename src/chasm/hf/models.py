"""Turn `--model user/repo` into a local folder by fetching it from the Hub cache.

Only a path that does not exist and looks like `owner/name` is treated as a repo id, so an
existing local file or folder always wins and a typo in a path still says "not found". The
download goes to the Hugging Face cache, never into the data folder.
"""

import os
import re
from pathlib import Path

from chasm.hf.hub import HubError, HubUnavailableError, explain

_REPO_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*")
_FILES = ["model.safetensors", "config.json", "README.md"]


def repo_id_of(path: Path) -> str | None:
    """`owner/name` when `path` is a non-existing relative two-part path, else None."""
    if path.exists() or path.is_absolute() or path.drive:
        return None
    text = path.as_posix()
    return text if _REPO_ID.fullmatch(text) else None


def _snapshot(repo_id: str) -> Path:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows: noisy, harmless
    try:
        import huggingface_hub
    except ImportError as exc:
        raise HubUnavailableError(
            "Hugging Face support is not installed: pip install 'chasm-2026[hf]'"
        ) from exc
    try:
        return Path(huggingface_hub.snapshot_download(repo_id, allow_patterns=_FILES))
    except Exception as exc:
        raise HubError(explain("fetch model", repo_id, exc)) from exc


def resolve_model(path: Path) -> Path:
    """`path` itself, or the cached folder of the Hub model it names."""
    repo = repo_id_of(path)
    return path if repo is None else _snapshot(repo)
