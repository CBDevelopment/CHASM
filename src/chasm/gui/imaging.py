"""The drawing as the browser sees it: a downscaled JPEG and the scale back to full size."""

import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from chasm.data import images
from chasm.data.errors import DataError


@dataclass(frozen=True)
class Display:
    """Full size and display size of one drawing. `scale = width / display_width`."""

    width: int
    height: int
    display_width: int
    display_height: int

    @property
    def scale(self) -> float:
        return self.width / self.display_width


def display_for(width: int, height: int, max_edge: int) -> Display:
    """Fit the long edge to `max_edge`, never upscaling (each image gets its own scale)."""
    if width < 1 or height < 1:
        raise DataError(f"Image has no pixels ({width}x{height})")
    factor = min(max_edge / max(width, height), 1.0)
    return Display(width, height, max(1, round(width * factor)), max(1, round(height * factor)))


def render_jpeg(path: Path, max_edge: int, *, quality: int = 85) -> tuple[bytes, Display]:
    """Decode `path` as RGB (gray, palette and RGBA images are converted), shrink, encode."""
    try:
        with Image.open(path) as im:
            disp = display_for(*images.oriented_size(im), max_edge)
            if (disp.display_width, disp.display_height) != images.oriented_size(im):
                raw = (disp.display_width, disp.display_height)
                im.draft("RGB", raw[::-1] if images.swaps_axes(im) else raw)  # cheap JPEG shrink
            rgb = images.to_rgb(im)
            if rgb.size != (disp.display_width, disp.display_height):
                rgb = rgb.resize((disp.display_width, disp.display_height), Image.Resampling.BOX)
    except OSError as exc:
        raise DataError(f"Cannot read image {path}: {exc}") from exc
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    return buf.getvalue(), disp
