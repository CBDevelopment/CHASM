"""Training hyper-parameters of CHASM-SWPC, as a frozen dataclass.

Standard library only, so the CLI can read the defaults without importing torch and a pod entry
can parse it (Python 3.12 syntax). The values are those of the CHRONNOS code the paper used
(`train_chronnos.py`, `Trainer`) and of the paper's Tables 12/13: eight input channels, a
progressive U-Net grown from 8x8 to 512x512, Adam with betas (0, 0.99), learning rate 1e-3 halved
after every stage, batch `512 / res` and `min(100, 5120 / res)` epochs per stage.
"""

import json
from dataclasses import asdict, dataclass, replace
from typing import Any


@dataclass(frozen=True)
class Stage:
    """One training stage: `index` in the schedule, `step` of the model, `fade` or fixed."""

    index: int
    step: int
    resolution: int
    fade: bool

    @property
    def name(self) -> str:
        return f"{self.resolution:04d}_{'fade' if self.fade else 'fixed'}"


@dataclass(frozen=True)
class TrainParams:
    dims: tuple[int, ...] = (1024, 512, 256, 128, 64, 32, 16)
    convs: tuple[int, ...] = (3, 3, 3, 2, 2, 2, 1)
    start_resolution: int = 8
    max_resolution: int = 512
    lr: float = 1e-3
    betas: tuple[float, float] = (0.0, 0.99)
    weight_decay: float = 1e-8
    gamma: float = 0.5  # learning-rate factor applied after every stage
    dropout: float = 0.2
    channels: int = 8
    flip_prob: float = 0.5
    seed: int | None = None  # the paper did not fix a seed
    # Schedule: batch = batch_base // res, epochs = min(epochs_cap, epochs_base // res). The
    # defaults are the paper's (512 / res, min(100, 5120 / res)) and stay so when max_resolution
    # is lowered for a smoke test; tests lower them to make runs tiny.
    batch_base: int = 512
    epochs_base: int = 5120
    epochs_cap: int = 100
    # The old code added the new parameter groups of a fade-in with Adam's default lr (not the
    # decayed one). True keeps that behaviour (paper); False gives them the current decayed lr.
    legacy_param_group_lr: bool = True

    def __post_init__(self) -> None:
        if len(self.dims) != len(self.convs):
            raise ValueError("dims and convs must have the same length")
        if not self.dims:
            raise ValueError("at least one stage is required")
        if self.start_resolution < 1 or self.max_resolution < self.start_resolution:
            raise ValueError("need 1 <= start_resolution <= max_resolution")
        top = self.start_resolution * 2 ** (len(self.dims) - 1)
        if top != self.max_resolution:
            raise ValueError(
                f"{len(self.dims)} stages from {self.start_resolution} reach {top}, "
                f"not max_resolution {self.max_resolution}"
            )

    @property
    def resolutions(self) -> list[int]:
        """The resolution of each stage: 8, 16, ..., 512 for the paper's configuration."""
        return [self.start_resolution * 2**i for i in range(len(self.dims))]

    def batch_size(self, res: int) -> int:
        """Images per batch at `res`: `batch_base // res` (64 at 8, 1 at 512)."""
        return max(1, self.batch_base // res)

    def epochs(self, res: int) -> int:
        """Epochs per training step at `res`: `min(100, 5120 // res)`."""
        return max(1, min(self.epochs_cap, self.epochs_base // res))

    def stages(self) -> list[Stage]:
        """The schedule: a fixed stage at the start resolution, then fade-in and fixed for each."""
        out = [Stage(0, 0, self.start_resolution, False)]
        for step, res in enumerate(self.resolutions[1:], start=1):
            out.append(Stage(len(out), step, res, True))
            out.append(Stage(len(out), step, res, False))
        return out

    def truncated(self, max_resolution: int) -> "TrainParams":
        """The same configuration stopping at `max_resolution` (the schedule values are kept)."""
        n = 0
        while self.start_resolution * 2**n < max_resolution:
            n += 1
        if self.start_resolution * 2**n != max_resolution or n >= len(self.dims):
            raise ValueError(
                f"max resolution must be one of {self.resolutions}, got {max_resolution}"
            )
        return replace(
            self, dims=self.dims[: n + 1], convs=self.convs[: n + 1], max_resolution=max_resolution
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "TrainParams":
        data: dict[str, Any] = json.loads(text)
        for key in ("dims", "convs", "betas"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)
