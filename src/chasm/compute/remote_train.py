"""Train CHASM-SWPC on a remote GPU: which files a run needs, whether they fit, what the pod runs.

Domain layer (no typer/rich). It builds on `remote_common` (wheel, volume layout, lean job spec)
and touches no network: the upload plan is computed from local files only, and the volume check
takes the volume's listing as an argument (the command fetches it, read-only, on a real launch).

Volume layout this module owns (see `remote_common` for the rest):

    data/aia/<year>/<wavelength>/<date>.fits          only the 8 maps of each day the run uses
    data/chasm_swpc_1407_input_masks/512/<date>.npy   only the masks of those days
    data/train_days/<dataset>-<n>d-<sha8>.txt         the exact day list the pod trains on
    data_extra/aia/...                                converted overlay maps (`--extra-aia-dir`)
    runs/<job id>/                                    stage checkpoint (latest only), run.json
    jobs/<job id>/outputs/                            final_model.pt, run.json, history.json,
                                                      done.json

The pod reads the day list instead of re-selecting days, so what was uploaded is exactly what is
trained on, whatever `--limit` and the local overlay folders did.
"""

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from chasm.compute import remote_common
from chasm.compute.base import ComputeError, GpuOfferLike, ProgressCallback
from chasm.compute.jobs import job_key
from chasm.compute.remote_common import (
    DATA_PREFIX,
    EXTRA_DATA_PREFIX,
    RUNS_PREFIX,
    Wheel,
    mount_root,
    pod_argv,
)
from chasm.compute.spec import DEFAULT_MOUNT, JobSpec, VolumeRef
from chasm.data import dates as dates_mod
from chasm.data.errors import DataError
from chasm.data.sdo import MASK_DIR, WAVELENGTHS, SdoDataset
from chasm.train import days as days_mod

EXTRAS = "remote-train"  # the lean extra in pyproject.toml; torch comes from the pod image
# Installed on the pod next to the chasm wheel (which goes in with --no-deps). Unpinned on purpose:
# the image's numpy stays if it already works. tests/test_train_remote.py checks this list against
# the `remote-train` extra.
LEAN_REQUIREMENTS = ("numpy", "astropy")
REMOTE_MODULE = "chasm.train.remote"
DAYS_PREFIX = f"{DATA_PREFIX}/train_days"

# What a run puts on the volume besides the data (measured in docs/training-data-findings.md
# section 8: 66.9 M parameters, so these hold for every --max-resolution).
STAGE_CHECKPOINT_BYTES = 805_000_000  # model + Adam state; only the latest is kept ...
CHECKPOINT_OVERLAP_BYTES = (
    STAGE_CHECKPOINT_BYTES  # ... but the old one stays until the new is saved
)
FINAL_MODEL_BYTES = 268_000_000  # final_model.pt (weights only)
RUN_FILES_BYTES = 5_000_000  # run.json, history.json, done.json, log
VOLUME_MARGIN_BYTES = 150_000_000  # the wheel, status files and filesystem slack
VOLUME_GB_BYTES = 1_000_000_000  # a "GB" of volume size counted as decimal: never overstates room

# Time estimate (docs/training-data-findings.md section 8: FLOP counts, not a GPU measurement).
ESTIMATE_GPU_HOURS = (3.0, 8.0)
SMOKE_MAX_HOURS = 0.5
FULL_MAX_HOURS = 10.0

# ---- GPU choice and the offline price table ---------------------------------------------

# 24 GB class: 67 M parameters, batch up to 64 at 8 px and 1 at 512 px, a few GB of activations.
GPU_MIN_GB, GPU_MAX_GB = 24, 48
DEFAULT_GPU = "NVIDIA RTX A5000"
# USD per GPU-hour, deliberately above Runpod's usual secure-cloud rates so a worst case computed
# offline never understates the bill. Only used when Runpod is not asked (`--dry-run`); a real
# launch shows the live catalog price. Not a quote.
DEFAULT_GPU_PRICES: dict[str, float] = {
    "NVIDIA RTX A5000": 0.50,
    "NVIDIA GeForce RTX 3090": 0.70,
    "NVIDIA A40": 0.70,
    "NVIDIA L4": 0.60,
    "NVIDIA GeForce RTX 4090": 1.00,
    "NVIDIA RTX A6000": 0.90,
    "NVIDIA L40S": 1.20,
    "NVIDIA A100 80GB PCIe": 2.20,
    "NVIDIA H100 PCIe": 3.00,
}
FALLBACK_PRICE = 3.00  # a GPU not in the table: assume the top of it


def default_price(gpu_id: str) -> tuple[float, bool]:
    """`(USD per hour, known)` from the offline table; unknown GPUs get the highest price."""
    price = DEFAULT_GPU_PRICES.get(gpu_id)
    return (price, True) if price is not None else (FALLBACK_PRICE, False)


def propose_gpu(offers: Sequence[GpuOfferLike], datacenter: str) -> str | None:
    """The cheapest rentable 24-48 GB GPU in `datacenter` (from the live catalog), else None.

    "Rentable" is what `chasm runpod gpus` lists by default: priced, in stock somewhere and in
    the volume's datacenter.
    """
    best: tuple[float, str] | None = None
    for o in offers:
        price = o.price
        stock = o.datacenters.get(datacenter, "")
        if not price or price <= 0 or o.id == "unknown" or o.availability in (None, "NONE"):
            continue
        if stock in ("", "NONE") or not GPU_MIN_GB <= o.memory_gb <= GPU_MAX_GB:
            continue
        if best is None or (price, o.id) < best:
            best = (price, o.id)
    return best[1] if best else None


# ---- what to upload ---------------------------------------------------------------------


@dataclass(frozen=True)
class UploadItem:
    """One file of the plan: a local file, or in-memory text (the day list)."""

    key: str  # object key on the volume
    size: int
    kind: str  # fits | extra-fits | mask | days
    local: Path | None = None
    content: bytes | None = None


@dataclass(frozen=True)
class TrainPlan:
    dataset: str
    limit: int | None
    days: tuple[str, ...]  # the training days, sorted
    candidates: int  # train-split days considered
    skipped: tuple[days_mod.SkippedDay, ...]
    items: tuple[UploadItem, ...]
    days_key: str
    extra_overlay: bool  # at least one file comes from an --extra-aia-dir overlay

    @property
    def total_bytes(self) -> int:
        return sum(i.size for i in self.items)

    def bytes_by_kind(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in self.items:
            out[i.kind] = out.get(i.kind, 0) + i.size
        return out

    def count_by_kind(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in self.items:
            out[i.kind] = out.get(i.kind, 0) + 1
        return out

    def split_by_volume(
        self, objects: Mapping[str, int]
    ) -> tuple[list[UploadItem], list[UploadItem]]:
        """`(to upload, already there)`: a file with the same key and size is skipped."""
        todo = [i for i in self.items if objects.get(i.key) != i.size]
        have = [i for i in self.items if objects.get(i.key) == i.size]
        return todo, have


def plan_training_upload(
    data_dir: Path,
    dataset: str,
    *,
    limit: int | None = None,
    extra_aia_dirs: Sequence[Path] = (),
) -> TrainPlan:
    """The files a run on `dataset`'s train split needs, from the local files only.

    Days are chosen exactly as `chasm train run` does (`scan_days`: the train split, spread evenly
    for `--limit`, unusable days skipped and replaced). Cached cubes are ignored: the pod reads
    FITS. Per used day that is the 8 maps and the mask, nothing else; the day list itself is
    included so the pod trains on precisely these days. Needs astropy (FITS headers are read).
    """
    try:
        all_days = dates_mod.read_dates(dates_mod.dates_file(data_dir, dataset))
    except DataError as exc:
        raise ComputeError(str(exc)) from exc
    train_days, _test = dates_mod.split_by_month(all_days)
    sdo = SdoDataset(data_dir, list(extra_aia_dirs))
    scan = days_mod.scan_days(sdo, train_days, cubes_dir=None, limit=limit)
    if not scan.used:
        raise ComputeError(
            f"No usable training day in {dataset} ({scan.counts()}). "
            "Raw 4096 px days need --extra-aia-dir with converted maps."
        )
    extras = [p.resolve() for p in extra_aia_dirs]
    items: list[UploadItem] = []
    overlay = False
    for date in scan.used:
        year = dates_mod.year_of(date)
        for wavelength in WAVELENGTHS:
            path = sdo.aia_path(date, wavelength)
            resolved = path.resolve()
            from_overlay = any(resolved.is_relative_to(root) for root in extras)
            overlay = overlay or from_overlay
            prefix = EXTRA_DATA_PREFIX if from_overlay else DATA_PREFIX
            items.append(
                UploadItem(
                    key=f"{prefix}/aia/{year}/{wavelength}/{date}.fits",
                    size=path.stat().st_size,
                    kind="extra-fits" if from_overlay else "fits",
                    local=path,
                )
            )
        mask = sdo.mask_path(date)
        items.append(
            UploadItem(
                key=f"{DATA_PREFIX}/{MASK_DIR}/{date}.npy",
                size=mask.stat().st_size,
                kind="mask",
                local=mask,
            )
        )
    text = ("\n".join(scan.used) + "\n").encode("ascii")
    digest = hashlib.sha256(text).hexdigest()[:8]
    days_key = f"{DAYS_PREFIX}/{dataset}-{len(scan.used)}d-{digest}.txt"
    items.append(UploadItem(days_key, len(text), "days", content=text))
    return TrainPlan(
        dataset=dataset,
        limit=limit,
        days=tuple(scan.used),
        candidates=scan.candidates,
        skipped=tuple(scan.skipped),
        items=tuple(items),
        days_key=days_key,
        extra_overlay=overlay,
    )


def upload_plan(
    uploader: remote_common.Uploader,
    plan: TrainPlan,
    objects: Mapping[str, int] | None = None,
    *,
    on_progress: ProgressCallback | None = None,
    scratch: Path,
) -> tuple[int, int]:
    """Copy what the volume lacks; returns `(files uploaded, files skipped)`.

    `objects` is the volume listing (so unchanged files cost no request at all); without it each
    file is checked by the uploader (same-size objects are skipped, never overwritten blindly).
    The day list is written to `scratch` first. Resumable: finished files are skipped on re-run.
    """
    uploaded = skipped = 0
    for item in plan.items:
        if objects is not None and objects.get(item.key) == item.size:
            skipped += 1
            if on_progress:
                on_progress(item.size)
            continue
        local = item.local
        if local is None:
            assert item.content is not None
            local = scratch / Path(item.key).name
            local.write_bytes(item.content)
        outcome = uploader.upload_file(local, item.key, on_progress=on_progress)
        if outcome == "uploaded":
            uploaded += 1
        else:
            skipped += 1
    return uploaded, skipped


# ---- does it fit ------------------------------------------------------------------------


@dataclass(frozen=True)
class VolumeFit:
    capacity_bytes: int | None  # None: the provider did not say
    used_bytes: int  # everything on the volume now
    upload_bytes: int  # what the plan still has to send (unchanged files not counted)
    reused_bytes: int  # what the plan needs and the volume already has
    run_bytes: int  # checkpoints, final model, run files of this run
    margin_bytes: int
    measured: bool  # False: capacity and contents are assumptions (dry run)
    per_day_bytes: int  # average data bytes of one training day
    largest: tuple[tuple[str, int], ...] = field(default_factory=tuple)  # biggest files on it

    @property
    def needed_bytes(self) -> int:
        return self.upload_bytes + self.run_bytes + self.margin_bytes

    @property
    def free_bytes(self) -> int | None:
        return None if self.capacity_bytes is None else self.capacity_bytes - self.used_bytes

    @property
    def fits(self) -> bool:
        free = self.free_bytes
        return free is not None and self.needed_bytes <= free

    @property
    def shortfall_bytes(self) -> int:
        free = self.free_bytes
        return 0 if free is None else max(0, self.needed_bytes - free)

    def max_days(self) -> int | None:
        """How many training days fit on this volume, other needs unchanged (rough)."""
        free = self.free_bytes
        if free is None or self.per_day_bytes <= 0:
            return None
        fixed = self.run_bytes + self.margin_bytes
        return max(0, int((free - fixed) // self.per_day_bytes))


def run_bytes() -> int:
    """Worst case a run adds to the volume besides the data (see the constants above)."""
    return STAGE_CHECKPOINT_BYTES + CHECKPOINT_OVERLAP_BYTES + FINAL_MODEL_BYTES + RUN_FILES_BYTES


def check_volume_fit(
    plan: TrainPlan,
    objects: Mapping[str, int],
    capacity_gb: int | None,
    *,
    measured: bool = True,
) -> VolumeFit:
    """Compare what the run needs with the free space of the volume. Resizes nothing."""
    todo, have = plan.split_by_volume(objects)
    data_bytes = sum(i.size for i in plan.items if i.kind != "days")
    n_days = max(len(plan.days), 1)
    largest = tuple(sorted(objects.items(), key=lambda kv: (-kv[1], kv[0]))[:5])
    return VolumeFit(
        capacity_bytes=None if capacity_gb is None else capacity_gb * VOLUME_GB_BYTES,
        used_bytes=sum(objects.values()),
        upload_bytes=sum(i.size for i in todo),
        reused_bytes=sum(i.size for i in have),
        run_bytes=run_bytes(),
        margin_bytes=VOLUME_MARGIN_BYTES,
        measured=measured,
        per_day_bytes=data_bytes // n_days,
        largest=largest,
    )


def _gb(n: float) -> str:
    return f"{n / 1e9:.2f} GB"


def refusal_message(fit: VolumeFit, plan: TrainPlan, *, datacenter: str = "EU-RO-1") -> str:
    """Why the run does not fit and the options (nothing is resized or deleted by chasm)."""
    free = fit.free_bytes
    if free is None:
        return (
            "Cannot tell how big the volume is, so cannot check that this run fits. "
            "Set the size with --volume-gb or use a provider that reports it."
        )
    lines = [
        f"This run does not fit on the volume: it needs {_gb(fit.needed_bytes)} "
        f"({_gb(fit.upload_bytes)} of data to upload, {_gb(fit.run_bytes)} of checkpoints and "
        f"the final model, {_gb(fit.margin_bytes)} margin) and {_gb(max(free, 0))} is free "
        f"({_gb(fit.used_bytes)} of {_gb(fit.capacity_bytes or 0)} used). "
        f"Short by {_gb(fit.shortfall_bytes)}.",
        "Options (chasm resizes and deletes nothing on the volume):",
    ]
    days = fit.max_days()
    if days is not None and plan.days:
        lines.append(
            f"  1. A smaller run: --limit {days} days would fit "
            f"(this plan uses {len(plan.days)}; about {_gb(fit.per_day_bytes)} per day)."
        )
    else:
        lines.append("  1. A smaller run: lower --limit.")
    big = [f"{key} ({_gb(size)})" for key, size in fit.largest[:3]]
    lines.append(
        "  2. Free space yourself (the Runpod console's file browser or the S3 API); the largest "
        f"files on the volume are: {'; '.join(big) or 'none'}. Deleting a file the next job "
        "needs just makes that job re-download or re-upload it."
    )
    want = math.ceil((fit.used_bytes + fit.needed_bytes) * 1.1 / VOLUME_GB_BYTES)
    lines.append(
        f"  3. A bigger volume: volumes cannot be resized in place, so create a larger one "
        f"(`chasm runpod volume create --name chasm --size {max(want, 10)} --datacenter "
        f"{datacenter} --dry-run` shows the cost), set CHASM_RUNPOD_VOLUME_ID to it and run "
        "again; the data is uploaded again."
    )
    return "\n".join(lines)


# Dry runs never ask Runpod what is on the volume. This is what the setup left there (known from
# the SAM runs and the setup guide); a real launch measures instead.
ASSUMED_VOLUME_GB = 10
ASSUMED_VOLUME_OBJECTS: dict[str, int] = {
    "checkpoints/sam_vit_h_4b8939.pth": 2_564_550_879,  # the SAM vit_h checkpoint
    "data/drawings/(one year of drawings, assumed)": 160_000_000,
    "(wheels, job logs and status files, assumed)": 20_000_000,
}


# ---- what the pod runs ------------------------------------------------------------------


def run_dir(job_id: str, mount: str = DEFAULT_MOUNT) -> str:
    return f"{mount_root(mount)}/{RUNS_PREFIX}/{job_id}"


def output_dir(job_id: str, mount: str = DEFAULT_MOUNT) -> str:
    return f"{mount_root(mount)}/{job_key(job_id, 'outputs')}"


def pod_command(
    plan: TrainPlan,
    job_id: str,
    *,
    max_resolution: int = 512,
    seed: int | None = None,
    legacy_lr: bool = True,
    mount: str = DEFAULT_MOUNT,
) -> tuple[str, ...]:
    """The job's argv: the lean entry point. Every path is final (no placeholders), so what a
    dry run prints is exactly what the pod runs."""
    root = mount_root(mount)
    args = [
        "--data-dir",
        f"{root}/{DATA_PREFIX}",
        "--days-file",
        f"{root}/{plan.days_key}",
        "--dataset",
        plan.dataset,
        "--job-id",
        job_id,
        "--run-dir",
        run_dir(job_id, mount),
        "--out",
        output_dir(job_id, mount),
        "--max-resolution",
        str(max_resolution),
    ]
    if plan.extra_overlay:
        args += ["--extra-aia-dir", f"{root}/{EXTRA_DATA_PREFIX}"]
    if plan.limit is not None:
        args += ["--limit", str(plan.limit)]
    if seed is not None:
        args += ["--seed", str(seed)]
    if not legacy_lr:
        args.append("--decayed-param-group-lr")
    return pod_argv(REMOTE_MODULE, args)


def describe_wheel(path: Path, *, mount: str = DEFAULT_MOUNT) -> Wheel:
    """Hash `path`; the pod installs it with the `remote-train` extra."""
    return remote_common.describe_wheel(path, mount=mount, extras=EXTRAS)


def make_spec(
    volume: VolumeRef,
    command: Sequence[str],
    gpus: Sequence[str],
    *,
    requirement: str,
    max_hours: float | None,
    job_id: str,
    container_disk_gb: int = 50,
) -> JobSpec:
    """A JobSpec for the training job (the same lean install and launch path as SAM)."""
    return remote_common.lean_spec(
        "train",
        volume,
        command,
        gpus,
        requirement=requirement,
        requirements=LEAN_REQUIREMENTS,
        max_hours=max_hours,
        container_disk_gb=container_disk_gb,
        job_id=job_id,
    )
