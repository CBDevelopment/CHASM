"""CHASM-SWPC on Hugging Face: where it lives, how to pull it, how to load a model from it.

No CLI concerns here; `chasm.commands.hf` wraps it. Needs the `hf` extra only for real network
use; importing this package is free.
"""

from chasm.hf.download import Plan, PlannedFile, plan, run
from chasm.hf.hub import Hub, HubError, HubFile, HubUnavailableError, make_hub, matching
from chasm.hf.models import repo_id_of, resolve_model
from chasm.hf.repo import (
    DATASET_GROUPS,
    DATASET_REPO,
    GROUPS,
    MODELS_GROUP,
    OWNER,
    VARIANTS,
    Source,
    group_of,
    model_repo,
    sources,
)

__all__ = [
    "DATASET_GROUPS",
    "DATASET_REPO",
    "GROUPS",
    "MODELS_GROUP",
    "OWNER",
    "VARIANTS",
    "Hub",
    "HubError",
    "HubFile",
    "HubUnavailableError",
    "Plan",
    "PlannedFile",
    "Source",
    "group_of",
    "make_hub",
    "matching",
    "model_repo",
    "plan",
    "repo_id_of",
    "resolve_model",
    "run",
    "sources",
]
