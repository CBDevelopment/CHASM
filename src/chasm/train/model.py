"""The CHRONNOS network used by CHASM-SWPC: a progressively grown U-Net.

A port of `chronnos/train/model.py` (Jarolim et al. 2021) that keeps the class names, the module
tree and every attribute name of the original, so the published weights (whole pickled modules)
map one to one onto these classes (see `chasm.train.compat`). That is why `DownBlock` and
`UpBlock` keep their redundant `module_list`, and why a fixed-mode `CHRONNOS` still holds its
`*_fade` aliases: they are part of the published state dicts.

Dropped from the original: the unused `SCAN` model, `encode`, the `Trainer` (see M3), prints and
hard-coded `.cuda()`.

Growth: a `CHRONNOS` starts at the lowest resolution (`step` 0, fixed mode). `createFadeIn()` adds
a down/up block pair for the next resolution and blends it in with `alpha` (0 = the old path
only, 1 = the new path only); `createFixed()` then folds the pair into the core. Input is
`(N, channels, H, W)` in `[-1, 1]` and the output `(N, 1, H, W)` in `[0, 1]` (sigmoid).
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from chasm.train.params import TrainParams


class Conv2dBlock(nn.Module):
    """ReflectionPad + 3x3 Conv + BatchNorm + LeakyReLU(0.2) (+ Dropout2d)."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        activation: str = "leaky_relu",
        use_bias: bool = True,
        use_norm: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_bias = use_bias
        self.pad = nn.ReflectionPad2d(padding)
        self.norm = nn.BatchNorm2d(output_dim) if use_norm else None
        self.activation: nn.Module | None
        if activation == "leaky_relu":
            self.activation = nn.LeakyReLU(0.2, inplace=False)
        elif activation == "sigmoid":
            self.activation = nn.Sigmoid()
        else:
            self.activation = None
        self.conv = nn.Conv2d(input_dim, output_dim, kernel_size, stride, bias=self.use_bias)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0.0 else None

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(self.pad(x))
        if self.norm is not None:
            x = self.norm(x)
        if self.activation is not None:
            x = self.activation(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return x


class ConvTranspose2dBlock(nn.Module):
    """ConvTranspose (kernel 4, stride 2) + BatchNorm + LeakyReLU(0.2): doubles the resolution."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int = 4,
        stride: int = 2,
        padding: int = 1,
        activation: str = "leaky_relu",
        use_bias: bool = True,
    ) -> None:
        super().__init__()
        self.use_bias = use_bias
        self.norm = nn.BatchNorm2d(output_dim)
        self.activation: nn.Module | None
        if activation == "leaky_relu":
            self.activation = nn.LeakyReLU(0.2, inplace=False)
        else:
            self.activation = None
        self.conv = nn.ConvTranspose2d(
            input_dim, output_dim, kernel_size, stride, bias=self.use_bias, padding=padding
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(self.conv(x))
        if self.activation is not None:
            x = self.activation(x)
        return x


class FromImageModel(nn.Module):
    def __init__(self, image_channels: int, dim: int) -> None:
        super().__init__()
        self.conv = Conv2dBlock(image_channels, dim)

    def forward(self, x: Tensor) -> Tensor:
        y: Tensor = self.conv(x)
        return y


class ToMaskModel(nn.Module):
    def __init__(self, dim: int, n_classes: int) -> None:
        super().__init__()
        self.conv = Conv2dBlock(dim, n_classes, activation="sigmoid", use_norm=False)

    def forward(self, x: Tensor) -> Tensor:
        y: Tensor = self.conv(x)
        return y


class DownBlock(nn.Module):
    def __init__(self, dim: int, out_dim: int, n_convs: int, dropout: float = 0.2) -> None:
        super().__init__()
        if n_convs < 1:
            raise ValueError("a DownBlock needs at least 1 convolution block")
        self.convs = nn.Sequential(
            *[Conv2dBlock(dim, dim, dropout=dropout) for _ in range(n_convs)]
        )
        self.down = Conv2dBlock(dim, out_dim, stride=2)
        self.module_list = nn.ModuleList([self.convs, self.down])  # kept: part of the weights

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = self.convs(x)
        skip = x
        return self.down(x), skip


class UpBlock(nn.Module):
    def __init__(
        self, dim: int, out_dim: int, n_convs: int, n_skip: int = 1, dropout: float = 0.2
    ) -> None:
        super().__init__()
        if n_convs < 1:
            raise ValueError("an UpBlock needs at least 1 convolution block")
        self.up = ConvTranspose2dBlock(dim, out_dim, stride=2)
        self.convs = nn.Sequential(
            *[
                Conv2dBlock(out_dim * (1 + n_skip) if i == 0 else out_dim, out_dim, dropout=dropout)
                for i in range(n_convs)
            ]
        )
        self.module_list = nn.ModuleList([self.up, self.convs])  # kept: part of the weights

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = torch.cat([self.up(x), skip], dim=1)
        return self.convs(x)  # type: ignore[no-any-return]


class CoreModel(nn.Module):
    def __init__(self, dim: int, n_convs: int, dropout: float = 0.2) -> None:
        super().__init__()
        if n_convs <= 1:
            raise ValueError("the core needs at least 2 convolution blocks")
        self.module = nn.Sequential(
            *[Conv2dBlock(dim, dim, dropout=dropout) for _ in range(n_convs)]
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.module(x)  # type: ignore[no-any-return]


class CombinedCoreModel(nn.Module):
    """A down block, an inner core and an up block: what `createFixed` makes of a fade-in."""

    def __init__(self, down_block: DownBlock, core: nn.Module, up_block: UpBlock) -> None:
        super().__init__()
        self.down_block = down_block
        self.core = core
        self.up_block = up_block

    def forward(self, x: Tensor) -> Tensor:
        x, skip = self.down_block(x)
        x = self.core(x)
        y: Tensor = self.up_block(x, skip)
        return y


class CHRONNOS(nn.Module):
    """The progressive coronal-hole segmenter. See the module docstring for the growth protocol."""

    def __init__(
        self,
        n_dims: Sequence[int],
        n_convs: Sequence[int],
        image_channels: int,
        n_classes: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.image_channels = image_channels
        self.n_classes = n_classes
        self.step = 0
        self.n_dims = list(n_dims)
        self.n_convs = list(n_convs)
        self.dropout = dropout
        self.fade = False

        self.from_image = FromImageModel(image_channels, self.n_dims[self.step])
        self.down_sample = nn.AvgPool2d(2)
        self.core: nn.Module = CoreModel(
            self.n_dims[self.step], self.n_convs[self.step], dropout=self.dropout
        )
        self.up_sample = nn.UpsamplingNearest2d(scale_factor=2)
        self.to_mask = ToMaskModel(self.n_dims[self.step], n_classes)

    @classmethod
    def from_params(cls, params: TrainParams) -> "CHRONNOS":
        """A fresh model at stage 0 for these hyper-parameters (one class: the coronal hole)."""
        return cls(params.dims, params.convs, params.channels, 1, dropout=params.dropout)

    @classmethod
    def at_stage(cls, params: TrainParams, step: int, fade: bool) -> "CHRONNOS":
        """A fresh model grown to `step` (0-based); `fade` stops it in fade-in mode (step >= 1)."""
        if not 0 <= step < len(params.dims) or (fade and step == 0):
            raise ValueError(f"no such stage: step={step} fade={fade}")
        model = cls.from_params(params)
        for i in range(1, step + 1):
            model.createFadeIn()
            if i < step or not fade:
                model.createFixed()
        return model

    def createFadeIn(self) -> None:  # noqa: N802 (name kept from the original)
        if self.fade:
            raise RuntimeError("Model is already in fade in mode. Use createFixed first.")
        if self.step + 1 >= len(self.n_dims):
            raise RuntimeError("Model is already at its highest resolution.")
        self.step += 1
        self.fade = True
        self.from_image_fade = FromImageModel(self.image_channels, self.n_dims[self.step])
        self.down_block = DownBlock(
            self.n_dims[self.step],
            self.n_dims[self.step - 1],
            self.n_convs[self.step],
            self.dropout,
        )
        self.to_mask_fade = ToMaskModel(self.n_dims[self.step], self.n_classes)
        self.up_block = UpBlock(
            self.n_dims[self.step - 1],
            self.n_dims[self.step],
            self.n_convs[self.step],
            dropout=self.dropout,
        )

    def createFixed(self) -> None:  # noqa: N802 (name kept from the original)
        if not self.fade:
            raise RuntimeError("Model is already in fixed mode. Use createFadeIn first.")
        self.fade = False
        self.from_image = self.from_image_fade
        self.to_mask = self.to_mask_fade
        self.core = CombinedCoreModel(self.down_block, self.core, self.up_block)

    def forwardFadeIn(self, image: Tensor, alpha: float) -> Tensor:  # noqa: N802 (name kept from the original)
        if not self.fade:
            raise RuntimeError("Model currently in fixed mode. Use forward instead.")
        x_new, skip = self.down_block(self.from_image_fade(image))
        x_new = x_new * alpha

        x_old = self.from_image(self.down_sample(image))
        x_old = x_old * (1 - alpha)

        x = self.core(x_old + x_new)

        y_new: Tensor = self.to_mask_fade(self.up_block(x, skip)) * alpha
        y_old: Tensor = self.up_sample(self.to_mask(x)) * (1 - alpha)
        return y_old + y_new

    def forward(self, image: Tensor) -> Tensor:
        if self.fade:
            raise RuntimeError("Model currently in fade in mode. Use forwardFadeIn instead.")
        y: Tensor = self.to_mask(self.core(self.from_image(image)))
        return y
