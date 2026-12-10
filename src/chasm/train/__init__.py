"""Training and evaluation of the CHASM-SWPC detector (a CHRONNOS-style progressive U-Net).

Light modules (`params`, `metrics`) need only the standard library and numpy. `model` and
`compat` import torch and are loaded on demand, never by the base CLI.
"""

from chasm.train.params import TrainParams

__all__ = ["TrainParams"]
