"""Segment Anything: checkpoint catalog/download now; model loading and inference go here.

Heavy dependencies (torch, segment_anything) must only be imported inside `model.py` /
`segment.py`, never here, so `chasm sam list` stays fast and needs only httpx.
"""

from chasm.sam.checkpoints import (
    BASE_URL,
    CATALOG_URL,
    FALLBACK_CHECKPOINTS,
    RECOMMENDATIONS,
    Checkpoint,
    SamError,
    download,
    fetch_catalog,
    find_checkpoint,
    find_local_checkpoint,
    infer_model_type,
    is_complete,
    make_client,
    parse_catalog,
    remote_size,
)

__all__ = [
    "BASE_URL",
    "CATALOG_URL",
    "FALLBACK_CHECKPOINTS",
    "RECOMMENDATIONS",
    "Checkpoint",
    "SamError",
    "download",
    "fetch_catalog",
    "find_checkpoint",
    "find_local_checkpoint",
    "infer_model_type",
    "is_complete",
    "make_client",
    "parse_catalog",
    "remote_size",
]
