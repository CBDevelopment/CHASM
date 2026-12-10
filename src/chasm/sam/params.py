"""Tunable mask-generator parameters. Light module: safe to import from the CLI layer."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MaskParams:
    """Arguments for `SamAutomaticMaskGenerator`.

    Defaults are the values tuned for the SWPC drawings (they differ from SAM's own defaults).
    Each is exposed as a `chasm sam process-swpc` option and a `CHASM_SAM_*` env var.
    """

    points_per_side: int = 32
    pred_iou_thresh: float = 0.8
    stability_score_thresh: float = 0.8
    crop_n_layers: int = 1
    crop_n_points_downscale_factor: int = 2

    def as_kwargs(self) -> dict[str, int | float]:
        return asdict(self)
