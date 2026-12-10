"""Where the CHASM-SWPC release lives on Hugging Face and how its files are grouped.

The dataset repo holds one `.tar` per Zenodo folder (`aia.tar`, `drawings.tar`, ...) plus the
dates files. `chasm hf download` fetches the archives and unpacks each into `./data/<name>/`, which
gives the same tree `chasm zenodo download` makes, so every other command works unchanged. (Tens
of thousands of small files would hit the Hub's rate limits; a handful of archives does not.)
Parquet tables for `datasets.load_dataset` sit in `parquet/`; they belong to no group, so
`chasm hf download` never fetches them. Each model has its own repo
(`model.safetensors` plus `config.json`). No Hub or network code here, and no heavy imports.
"""

from dataclasses import dataclass

OWNER = "chopbeck"
DATASET_REPO = f"{OWNER}/chasm-swpc"
VARIANTS = ("971", "1112", "1407")
MODEL_SUBDIR = "chasm_swpc_models"  # under the data folder, as in the Zenodo layout


def model_repo(variant: str) -> str:
    return f"{OWNER}/chasm-swpc-{variant}"


@dataclass(frozen=True)
class Source:
    """One repo plus the glob patterns to take from it and where they land under the out folder."""

    repo_id: str
    repo_type: str  # "dataset" or "model"
    patterns: tuple[str, ...]
    subdir: str = ""  # relative to the out folder; "" mirrors the repo root


# Group name -> the archive that holds it (unpacked to a folder of the same name, as on Zenodo).
ARCHIVES: dict[str, str] = {
    "aia": "aia.tar",
    "masks": "chasm_swpc_1407_input_masks.tar",
    "drawings": "drawings.tar",
    "selections": "tool_selections.tar",
    "sam-masks": "sam_masks.tar",
    "predictions": "chasm_swpc_model_predictions.tar",
}
# Group name -> the repo files to fetch. Patterns use fnmatch semantics (`*` also matches `/`).
DATASET_GROUPS: dict[str, tuple[str, ...]] = {
    "dates": ("chasm_swpc_*_dates.txt", "README.md"),
    **{group: (name,) for group, name in ARCHIVES.items()},
}
MODELS_GROUP = "models"
GROUPS = (*DATASET_GROUPS, MODELS_GROUP)


def sources(
    groups: tuple[str, ...] | None = None, dataset_repo: str = DATASET_REPO
) -> list[Source]:
    """The sources to fetch for `groups` (all of them when empty or None). Unknown names raise."""
    chosen = tuple(groups) if groups else GROUPS
    unknown = [g for g in chosen if g not in GROUPS]
    if unknown:
        raise ValueError(f"unknown group(s) {', '.join(unknown)}; choose from {', '.join(GROUPS)}")
    out: list[Source] = []
    patterns = tuple(p for g in chosen if g in DATASET_GROUPS for p in DATASET_GROUPS[g])
    if patterns:
        out.append(Source(dataset_repo, "dataset", patterns))
    if MODELS_GROUP in chosen:
        out.extend(
            Source(
                model_repo(v),
                "model",
                ("model.safetensors", "config.json", "README.md"),
                f"{MODEL_SUBDIR}/CHASM_SWPC_{v}_model",
            )
            for v in VARIANTS
        )
    return out


def group_of(path: str) -> str | None:
    """The dataset group a repo path belongs to, or None (parquet/, .gitattributes, ...)."""
    by_archive = {name: group for group, name in ARCHIVES.items()}
    if path in by_archive:
        return by_archive[path]
    if path.startswith("chasm_swpc_") and path.endswith("_dates.txt"):
        return "dates"
    return None
