"""Build a SAM automatic mask generator on a device. Heavy: imports torch/segment_anything."""

import gc
import logging
import os
from pathlib import Path

import torch
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

from chasm.sam.checkpoints import SamError
from chasm.sam.params import MaskParams

log = logging.getLogger(__name__)


def resolve_device(spec: str | None = None) -> str:
    """`None`/"auto" -> cuda if available else cpu; otherwise validate and pass through."""
    if spec is None or spec == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    try:
        dev = torch.device(spec)
    except (RuntimeError, ValueError) as exc:
        raise SamError(f"Invalid device {spec!r} (try cpu, cuda, cuda:0)") from exc
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SamError(f"Device {spec!r} requested but CUDA is not available")
    return str(dev)


def build_mask_generator(
    checkpoint: Path, model_type: str, params: MaskParams, device: str
) -> SamAutomaticMaskGenerator:
    """Load `checkpoint` onto `device` and wrap it in a mask generator."""
    if device.startswith("cuda"):
        # Must be set before CUDA initialises; reduces fragmentation on big images.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if model_type not in sam_model_registry:
        raise SamError(
            f"Unknown model type {model_type!r}; choose from {sorted(sam_model_registry)}"
        )
    log.info("Loading %s (%s) on %s", checkpoint.name, model_type, device)
    sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
    sam.to(device=device)
    return SamAutomaticMaskGenerator(model=sam, **params.as_kwargs())


def release(device: str) -> None:
    """Free cached accelerator memory after the generator has been dropped."""
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()  # type: ignore[no-untyped-call]
