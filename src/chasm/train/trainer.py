"""Progressive-growing training of the CHRONNOS model: a port of the old `Trainer`.

Schedule (`TrainParams.stages`): a fixed stage at the start resolution (8 px), then for every
higher resolution a fade-in stage followed by a fixed stage. Per stage: batch `512 // res` and
`min(100, 5120 // res)` epochs. During a fade-in `alpha` ramps linearly from 0 to 1 over the epochs
(per batch, as `np.linspace(epoch_alpha, epoch_alpha + 1/epochs, n_batches)` in the old code).

Loss (old code): per-pixel BCE; positives weight 1, negatives weight `norm = sum(y) / sum(1 - y)`
over all training labels at the stage resolution; mean over the batch.

Optimizer: Adam(lr 1e-3, betas (0, 0.99), weight decay 1e-8) and ExponentialLR(gamma 0.5) stepped
once per resolution (before its fade-in). Quirk kept behind `TrainParams.legacy_param_group_lr`
(default True): at each fade-in the old code added the new blocks with `add_param_group`, which
gives them Adam's default lr (1e-3) instead of the already decayed one, so they train at 1e-3 for
their own resolution and decay only afterwards. False gives them the decayed lr.

Reproducibility: with a seed, everything random in a stage (new weights, dropout, shuffling, flips)
is re-seeded from `(seed, stage index)` at the stage start, so a resumed run continues exactly like
an uninterrupted one. Without a seed one is drawn and recorded (`seedFixed` false), as the paper's
runs were not seeded. No printing: progress goes to a callback.

Checkpoints (`chasm.train.compat`): after every stage `ch_<res>_<fade|non-fade>_model.pt` with
model, optimizer and scheduler state; only the latest is kept unless `keep_all_stages`. The run
ends with `final_model.pt` (no optimizer state) and `run.json`.

Python 3.12 syntax only (a pod may import this).
"""

import json
import logging
import math
import platform
import re
import secrets
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import binary_cross_entropy
from torch.utils.data import DataLoader

from chasm.train import compat
from chasm.train.dataset import CHDataset
from chasm.train.days import DayStore, SkippedDay
from chasm.train.model import CHRONNOS
from chasm.train.params import Stage, TrainParams

log = logging.getLogger(__name__)

RUN_FORMAT = "chasm-train-run"
RUN_FILE = "run.json"
FINAL_FILE = "final_model.pt"
_CKPT = re.compile(r"ch_(\d{4})_(fade|non-fade)_model\.pt")


class TrainingError(Exception):
    """Training cannot start or continue (bad setup, no data, a run already in the folder)."""


class NaNLossError(TrainingError):
    """The loss became NaN or infinite."""


@dataclass
class Progress:
    """What the callback receives. `kind`: warm | stage_start | iteration | epoch | stage_end."""

    kind: str
    stage: Stage | None = None
    epoch: int = 0
    epochs: int = 0
    iteration: int = 0
    iterations: int = 0
    loss: float | None = None
    alpha: float | None = None
    message: str = ""


@dataclass
class StageRecord:
    index: int
    name: str
    resolution: int
    fade: bool
    batch: int
    epochs: int
    iterations: int  # optimizer steps taken in the stage
    norm: float  # the negative-pixel loss weight
    lrs: list[float]  # learning rate of each parameter group at the stage start
    epoch_losses: list[float]
    seconds: float
    seconds_per_iteration: float


@dataclass
class RunResult:
    out_dir: Path
    final_model: Path
    seed: int
    seed_fixed: bool
    stages: list[StageRecord]
    resumed_from: int | None
    seconds: float


ProgressFn = Callable[[Progress], None]


def checkpoint_name(stage: Stage) -> str:
    return f"ch_{stage.resolution:04d}_{'fade' if stage.fade else 'non-fade'}_model.pt"


def weighted_bce(pred: Tensor, target: Tensor, norm: float) -> Tensor:
    """The old loss: BCE per pixel, positives x1, negatives x `norm`, mean over everything."""
    loss = binary_cross_entropy(pred, target, reduction="none")
    return torch.mean(loss * target + loss * (1 - target) * norm)


def alpha_ramp(epoch: int, epochs: int, iterations: int) -> np.ndarray:
    """Per-batch `alpha` of one fade-in epoch: linear from `epoch/epochs` to `(epoch+1)/epochs`."""
    start = epoch / epochs
    return np.linspace(start, start + 1.0 / epochs, iterations)


def _seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker its own flip generator (derived from the loader's seed)."""
    info = torch.utils.data.get_worker_info()
    if info is not None and isinstance(info.dataset, CHDataset):
        info.dataset.rng = np.random.default_rng([info.seed % (2**32), worker_id])


def _versions() -> dict[str, str]:
    try:
        chasm = metadata.version("chasm-2026")
    except metadata.PackageNotFoundError:
        chasm = "unknown"
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "chasm": chasm,
    }


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    tmp = path.with_name(path.name + ".part")
    try:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@dataclass
class _State:
    model: CHRONNOS
    opt: torch.optim.Adam
    sched: torch.optim.lr_scheduler.ExponentialLR


class Trainer:
    def __init__(
        self,
        params: TrainParams,
        store: DayStore,
        days: Sequence[str],
        out_dir: str | Path,
        *,
        device: str = "cpu",
        workers: int = 0,
        keep_all_stages: bool = False,
        progress: ProgressFn | None = None,
        run_info: Mapping[str, Any] | None = None,
    ) -> None:
        self.params = params
        self.store = store
        self.days = sorted(days)
        self.out_dir = Path(out_dir)
        self.device = torch.device(device)
        self.workers = workers
        self.keep_all_stages = keep_all_stages
        self.progress = progress or (lambda _p: None)
        self.run_info = dict(run_info or {})
        self.seed_fixed = params.seed is not None
        self.seed = params.seed if params.seed is not None else secrets.randbits(31)
        self.skipped: list[SkippedDay] = []
        self.records: list[StageRecord] = []
        self._started = datetime.now(UTC)

    # ------------------------------------------------------------------------ model state

    def _seed_stage(self, stage: Stage) -> np.random.Generator:
        """Re-seed everything random for `stage`; returns the flip generator."""
        torch.manual_seed(self.seed * 1000 + stage.index)
        return np.random.default_rng([self.seed, stage.index])

    def _new_group(self, model: CHRONNOS, sched: torch.optim.lr_scheduler.ExponentialLR) -> None:
        group: dict[str, Any] = {
            "params": list(model.down_block.parameters())
            + list(model.up_block.parameters())
            + list(model.to_mask_fade.parameters())
            + list(model.from_image_fade.parameters())
        }
        opt = sched.optimizer
        if not self.params.legacy_param_group_lr:
            group["lr"] = opt.param_groups[0]["lr"]  # the decayed rate, not Adam's default
        opt.add_param_group(group)

    def _fresh(self) -> _State:
        p = self.params
        self._seed_stage(p.stages()[0])
        model = CHRONNOS.from_params(p).to(self.device)
        opt = torch.optim.Adam(
            model.parameters(), lr=p.lr, betas=p.betas, weight_decay=p.weight_decay
        )
        return _State(model, opt, torch.optim.lr_scheduler.ExponentialLR(opt, gamma=p.gamma))

    def _enter(self, st: _State, stage: Stage) -> None:
        """Move the model from the end of the previous stage into `stage`."""
        if stage.index == 0:
            return
        self._seed_stage(stage)
        if stage.fade:
            st.sched.step()
            st.model.createFadeIn()
            st.model.to(self.device)
            self._new_group(st.model, st.sched)
        else:
            st.model.createFixed()

    def _replay(self, upto: Stage) -> _State:
        """Rebuild model and optimizer groups as they were at the end of `upto` (no weights)."""
        st = self._fresh()
        with warnings.catch_warnings():
            # the scheduler steps without an optimizer step in between; the state is loaded after
            warnings.simplefilter("ignore", UserWarning)
            for stage in self.params.stages()[1 : upto.index + 1]:
                self._enter(st, stage)
        return st

    # ------------------------------------------------------------------------ checkpoints

    def _latest_checkpoint(self) -> Stage | None:
        by_name = {checkpoint_name(s): s for s in self.params.stages()}
        found = [by_name[p.name] for p in self.out_dir.glob("ch_*_model.pt") if p.name in by_name]
        return max(found, key=lambda s: s.index) if found else None

    def _save_stage(self, st: _State, stage: Stage, record: StageRecord) -> None:
        path = compat.save_checkpoint(
            self.out_dir / checkpoint_name(stage),
            st.model,
            self.params,
            extra={
                "stage": stage.index,
                "seed": self.seed,
                "seedFixed": self.seed_fixed,
                "days": self.days,
                "history": [asdict(r) for r in self.records],
            },
            trainer={"optimizer": st.opt.state_dict(), "scheduler": st.sched.state_dict()},
        )
        if not self.keep_all_stages:
            for old in self.out_dir.glob("ch_*_model.pt"):
                if old != path:
                    old.unlink(missing_ok=True)

    def _resume(self, stage: Stage) -> _State:
        ckpt = compat.load_checkpoint(self.out_dir / checkpoint_name(stage), map_location="cpu")
        saved = ckpt.params
        keys = ("dims", "convs", "start_resolution", "max_resolution", "channels", "lr", "betas")
        if any(getattr(saved, k) != getattr(self.params, k) for k in keys):
            raise TrainingError("cannot resume: the saved run used different model parameters")
        if ckpt.extra.get("days") != self.days:
            raise TrainingError("cannot resume: the saved run used a different set of days")
        if ckpt.trainer is None:
            raise TrainingError("cannot resume: the checkpoint has no optimizer state")
        if not self.seed_fixed:
            self.seed = int(ckpt.extra["seed"])
            self.seed_fixed = bool(ckpt.extra.get("seedFixed", False))
        elif int(ckpt.extra["seed"]) != self.seed:
            raise TrainingError(
                f"cannot resume: the saved run used seed {ckpt.extra['seed']}, not {self.seed}"
            )
        st = self._replay(stage)
        st.model.load_state_dict(ckpt.model.state_dict())
        st.model.to(self.device)
        st.opt.load_state_dict(ckpt.trainer["optimizer"])
        st.sched.load_state_dict(ckpt.trainer["scheduler"])
        self.records = [StageRecord(**r) for r in ckpt.extra.get("history", [])]
        return st

    # ------------------------------------------------------------------------ training

    def _train_stage(self, st: _State, stage: Stage, days: Sequence[str]) -> StageRecord:
        p = self.params
        res, batch, epochs = (
            stage.resolution,
            p.batch_size(stage.resolution),
            p.epochs(stage.resolution),
        )
        rng = np.random.default_rng([self.seed, stage.index])
        ds = CHDataset(self.store, days, res, flip_prob=p.flip_prob, rng=rng)
        norm = ds.positive_weight()
        gen = torch.Generator().manual_seed(self.seed * 1000 + stage.index)
        loader = DataLoader(
            ds,
            batch_size=batch,
            shuffle=True,
            num_workers=self.workers,
            generator=gen,
            worker_init_fn=_seed_worker if self.workers else None,
            pin_memory=self.device.type == "cuda",
        )
        n_batches = len(loader)
        lrs = [float(g["lr"]) for g in st.opt.param_groups]
        self.progress(Progress("stage_start", stage, epochs=epochs, iterations=n_batches))
        started = time.perf_counter()
        epoch_losses: list[float] = []
        steps = 0
        for epoch in range(epochs):
            alphas = alpha_ramp(epoch, epochs, n_batches)
            st.model.train()
            total = 0.0
            for it, (x, y) in enumerate(loader):
                x, y = x.to(self.device), y.to(self.device)
                st.opt.zero_grad()
                alpha = float(alphas[it])
                pred = st.model.forwardFadeIn(x, alpha) if st.model.fade else st.model(x)
                loss = weighted_bce(pred, y, norm)
                value = float(loss.item())
                if not math.isfinite(value):
                    raise NaNLossError(
                        f"loss is {value} at resolution {res} "
                        f"({'fade-in' if stage.fade else 'fixed'}), epoch {epoch + 1}, "
                        f"iteration {it + 1}; stopping (lower the learning rate or check the data)"
                    )
                loss.backward()  # type: ignore[no-untyped-call]
                st.opt.step()
                steps += 1
                total += value
                self.progress(
                    Progress("iteration", stage, epoch + 1, epochs, it + 1, n_batches, value, alpha)
                )
            epoch_losses.append(total / n_batches)
            self.progress(
                Progress(
                    "epoch", stage, epoch + 1, epochs, n_batches, n_batches, epoch_losses[-1], alpha
                )
            )
        seconds = time.perf_counter() - started
        return StageRecord(
            stage.index,
            stage.name,
            res,
            stage.fade,
            batch,
            epochs,
            steps,
            norm,
            lrs,
            epoch_losses,
            seconds,
            seconds / max(steps, 1),
        )

    def run(self, *, resume: bool = False) -> RunResult:
        """Train every stage (only the remaining ones when resuming), writing into `out_dir`."""
        started = time.perf_counter()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stages = self.params.stages()
        latest = self._latest_checkpoint()
        if latest is not None and not resume:
            raise TrainingError(
                f"{self.out_dir} already holds a run (stage {latest.name}); "
                "use --resume to continue it or a new --out folder"
            )
        if not self.days:
            raise TrainingError("no training days")

        good, bad = self.store.warm(self.days, lambda d: self.progress(Progress("warm", message=d)))
        self.skipped = bad
        if not good:
            raise TrainingError("none of the training days could be read")
        if bad and resume and latest is not None:
            raise TrainingError("cannot resume: some days of the saved run are unreadable now")
        self.days = sorted(good)

        resumed_from: int | None = None
        if resume and latest is not None:
            st = self._resume(latest)
            resumed_from = latest.index
            todo = stages[latest.index + 1 :]
        else:
            st = self._fresh()
            todo = stages
        self._write_run("running", resumed_from, st.model)

        for stage in todo:
            self._enter(st, stage)
            record = self._train_stage(st, stage, self.days)
            self.records.append(record)
            self._save_stage(st, stage, record)
            self._write_run("running", resumed_from, st.model)
            self.progress(Progress("stage_end", stage, record.epochs, record.epochs))
        final = compat.save_checkpoint(
            self.out_dir / FINAL_FILE,
            st.model,
            self.params,
            extra={"seed": self.seed, "seedFixed": self.seed_fixed, "final": True},
        )
        total = time.perf_counter() - started
        self._write_run("completed", resumed_from, st.model, total)
        return RunResult(
            self.out_dir, final, self.seed, self.seed_fixed, self.records, resumed_from, total
        )

    def _write_run(
        self, status: str, resumed_from: int | None, model: CHRONNOS, seconds: float | None = None
    ) -> None:
        _write_json(
            self.out_dir / RUN_FILE,
            {
                "format": RUN_FORMAT,
                "version": 1,
                "status": status,
                "startedAt": self._started.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "params": json.loads(self.params.to_json()),
                "seed": self.seed,
                "seedFixed": self.seed_fixed,
                "device": str(self.device),
                "workers": self.workers,
                "resumedFromStage": resumed_from,
                "completedStages": len(self.records),
                "totalStages": len(self.params.stages()),
                "modelParameters": sum(p.numel() for p in model.parameters()),
                "days": {
                    "used": self.days,
                    "skipped": [asdict(s) for s in self.skipped],
                    **{
                        k: v
                        for k, v in self.run_info.get("days", {}).items()
                        if k not in ("used", "skipped")
                    },
                },
                "run": {k: v for k, v in self.run_info.items() if k != "days"},
                "stages": [asdict(r) for r in self.records],
                "seconds": seconds,
                "versions": _versions(),
            },
        )


__all__ = [
    "FINAL_FILE",
    "RUN_FILE",
    "NaNLossError",
    "Progress",
    "RunResult",
    "StageRecord",
    "Trainer",
    "TrainingError",
    "alpha_ramp",
    "checkpoint_name",
    "weighted_bce",
]
