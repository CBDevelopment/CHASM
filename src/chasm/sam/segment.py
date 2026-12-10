"""Run SAM automatic mask generation over a directory of images, optionally in parallel.

Heavy: imports cv2/numpy at module level, so import this lazily from command code.
torch is only touched through `chasm.sam.model`, which workers import on demand.

Parallelism is process-based and each worker loads its *own* copy of the model, so
`workers` multiplies memory use (vit_h is ~2.5 GB per copy). It pays off with several
GPUs (one worker per device) or a CPU box with spare cores/RAM; on a single GPU use 1.
"""

import logging
import multiprocessing as mp
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2

from chasm.data import names
from chasm.data.errors import DataError
from chasm.data.npz import save_npz
from chasm.sam.checkpoints import SamError
from chasm.sam.params import MaskParams

log = logging.getLogger(__name__)

Status = Literal["done", "skipped", "failed"]
MaskList = list[dict[str, Any]]
Generator = Any  # SamAutomaticMaskGenerator; typed Any to keep torch out of this module


@dataclass(frozen=True)
class Result:
    image: Path
    status: Status
    error: str | None = None


@dataclass(frozen=True)
class WorkerConfig:
    """Everything a worker needs to build its model; must stay picklable."""

    checkpoint: Path
    model_type: str
    params: MaskParams


def find_images(root: Path, *, recursive: bool = True) -> list[Path]:
    """Image files under `root`, sorted (shared rule: `chasm.data.names.find_images`)."""
    try:
        return names.find_images(root, recursive=recursive)
    except DataError as exc:
        raise SamError(str(exc)) from exc


def output_path(image: Path, root: Path, out_dir: Path) -> Path:
    """`root/2017/a.png` -> `out_dir/2017/a-SAM_masks.npz` (shared: `names.sam_output_path`)."""
    return names.sam_output_path(image, root, out_dir)


def generate_masks_for_image(generator: Generator, image_path: Path) -> MaskList:
    """Read `image_path` and return SAM's list of mask dicts."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise SamError(f"Could not read image {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Imported here so this module (and its tests) work without torch installed.
    import torch

    with torch.inference_mode():
        masks: MaskList = generator.generate(rgb)
    return masks


def save_masks(masks: MaskList, path: Path) -> None:
    """Write masks as a compressed .npz (`arr_0..arr_N`, one pickled dict each), atomically."""
    save_npz(path, **{f"arr_{i}": mask for i, mask in enumerate(masks)})


def _process_one(generator: Generator, image: Path, dest: Path) -> Result:
    try:
        save_masks(generate_masks_for_image(generator, image), dest)
    except Exception as exc:  # one bad image must not stop a multi-hour batch
        log.warning("failed %s: %s", image, exc)
        return Result(image, "failed", f"{type(exc).__name__}: {exc}")
    return Result(image, "done")


# ---- worker-process side ---------------------------------------------------------------

_worker_generator: Generator = None
_worker_device: str = "cpu"


def _init_worker(config: WorkerConfig, devices: "mp.Queue[str]") -> None:
    global _worker_generator, _worker_device
    from chasm.sam import model

    _worker_device = devices.get()
    _worker_generator = model.build_mask_generator(
        config.checkpoint, config.model_type, config.params, _worker_device
    )


def _worker_task(image: Path, dest: Path) -> Result:
    return _process_one(_worker_generator, image, dest)


# ---- orchestration ---------------------------------------------------------------------


def plan(
    images: Sequence[Path], root: Path, out_dir: Path, *, overwrite: bool
) -> tuple[list[tuple[Path, Path]], list[Result]]:
    """Split images into (image, dest) work items and already-done skips."""
    todo: list[tuple[Path, Path]] = []
    skipped: list[Result] = []
    for image in images:
        dest = output_path(image, root, out_dir)
        if dest.exists() and not overwrite:
            skipped.append(Result(image, "skipped"))
        else:
            todo.append((image, dest))
    return todo, skipped


def assign_devices(devices: Sequence[str], workers: int) -> list[str]:
    """Round-robin `devices` over `workers` (e.g. 2 GPUs, 4 workers -> 0,1,0,1)."""
    return [devices[i % len(devices)] for i in range(workers)]


def run(
    todo: Sequence[tuple[Path, Path]],
    config: WorkerConfig,
    devices: Sequence[str],
    *,
    workers: int = 1,
) -> Iterator[Result]:
    """Process `todo` and yield a `Result` per image as each finishes.

    One worker runs in-process (easy to debug, no pickling). More than one uses a spawn-based
    process pool; each worker builds its own model on a device from `devices`.
    """
    if workers < 1 or not devices:
        raise SamError("Need at least one worker and one device")
    workers = min(workers, max(len(todo), 1))

    if workers == 1:
        from chasm.sam import model

        generator = model.build_mask_generator(
            config.checkpoint, config.model_type, config.params, devices[0]
        )
        try:
            for image, dest in todo:
                yield _process_one(generator, image, dest)
        finally:
            del generator
            model.release(devices[0])
        return

    ctx = mp.get_context("spawn")  # fork + CUDA is unsafe
    queue: mp.Queue[str] = ctx.Queue()
    for dev in assign_devices(devices, workers):
        queue.put(dev)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx, initializer=_init_worker, initargs=(config, queue)
    ) as pool:
        futures: dict[Future[Result], Path] = {
            pool.submit(_worker_task, image, dest): image for image, dest in todo
        }
        for fut in as_completed(futures):
            try:
                result = fut.result()
            except Exception as exc:  # worker died (e.g. OOM kill) or failed to build its model
                result = Result(futures[fut], "failed", f"{type(exc).__name__}: {exc}")
            yield result
