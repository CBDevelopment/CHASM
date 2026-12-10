"""Drawing images as SAM saw them: EXIF orientation applied.

SAM masks are generated from `cv2.imread`, which honours the EXIF orientation tag, while PIL does
not unless asked. One published drawing (`boul_neutl_fd_20220323_0721`) is stored portrait with
orientation 6, so its masks are landscape. Every reader of drawing pixels or sizes must go through
here, or masks and image disagree.
"""

from PIL import Image, ImageOps

EXIF_ORIENTATION = 274
_SWAPS_AXES = frozenset({5, 6, 7, 8})  # orientations that rotate by 90 degrees


def swaps_axes(im: Image.Image) -> bool:
    return im.getexif().get(EXIF_ORIENTATION) in _SWAPS_AXES


def oriented_size(im: Image.Image) -> tuple[int, int]:
    """`(width, height)` after applying the EXIF orientation, from the header alone."""
    width, height = im.size
    return (height, width) if swaps_axes(im) else (width, height)


def to_rgb(im: Image.Image) -> Image.Image:
    """The image rotated upright per its EXIF tag, as RGB."""
    return ImageOps.exif_transpose(im).convert("RGB")
