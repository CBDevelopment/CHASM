"""Turn SDO imagery and annotator selections into CHASM-SWPC training inputs.

`prep.sdo` is numpy-only (resolution pyramid and the model's input normalization) so a lean pod
can import it. `prep.masks` needs OpenCV (Hough disk detection) and is imported on demand.
"""

from chasm.prep import sdo

__all__ = ["sdo"]
