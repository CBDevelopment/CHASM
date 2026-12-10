"""Display image rules (RND-03, RND-05, DAT-01, DAT-02, NAV-12)."""

import io
from pathlib import Path

import pytest
from PIL import Image

from chasm.data.errors import DataError
from chasm.gui.imaging import display_for, render_jpeg


def test_never_upscales() -> None:
    """RND-03: a small image is not enlarged."""
    d = display_for(200, 150, 1600)
    assert (d.display_width, d.display_height, d.scale) == (200, 150, 1.0)


def test_long_edge_capped_per_image() -> None:
    """RND-03, NAV-12: every image gets its own scale (wide and tall)."""
    wide = display_for(3300, 2550, 1600)
    assert (wide.display_width, wide.display_height) == (1600, 1236)
    assert wide.scale == pytest.approx(3300 / 1600)
    other = display_for(3010, 2296, 1600)
    assert other.display_width == 1600
    assert other.scale != wide.scale  # not reused from the first image
    tall = display_for(1000, 4000, 1600)
    assert (tall.display_width, tall.display_height) == (400, 1600)


def test_varied_sizes() -> None:
    """RND-05: no fixed size is assumed."""
    for w, h in ((3010, 2296), (3300, 2550), (3369, 2448), (17, 9)):
        d = display_for(w, h, 1600)
        assert max(d.display_width, d.display_height) <= 1600
        assert d.display_width >= 1 and d.display_height >= 1


def test_loads_rgb_jpeg(tmp_path: Path) -> None:
    """DAT-01."""
    p = tmp_path / "a.jpg"
    Image.new("RGB", (400, 300), (10, 20, 30)).save(p)
    data, disp = render_jpeg(p, 200)
    out = Image.open(io.BytesIO(data))
    assert out.format == "JPEG" and out.mode == "RGB"
    assert out.size == (200, 150) == (disp.display_width, disp.display_height)
    assert disp.scale == 2.0


def test_gray_and_rgba_converted(tmp_path: Path) -> None:
    """DAT-02."""
    g = tmp_path / "g.png"
    Image.new("L", (50, 40), 128).save(g)
    a = tmp_path / "a.png"
    Image.new("RGBA", (50, 40), (1, 2, 3, 4)).save(a)
    for p in (g, a):
        data, _ = render_jpeg(p, 1600)
        assert Image.open(io.BytesIO(data)).mode == "RGB"


def test_corrupt_image_raises_data_error(tmp_path: Path) -> None:
    """ERR-01."""
    p = tmp_path / "bad.jpg"
    p.write_bytes(b"not an image")
    with pytest.raises(DataError):
        render_jpeg(p, 1600)


def test_render_jpeg_applies_exif_orientation(tmp_path: Path) -> None:
    """A portrait-stored drawing with orientation 6 is displayed landscape, as its masks are."""
    path = tmp_path / "rotated.jpg"
    im = Image.new("RGB", (40, 60), (250, 250, 250))
    exif = Image.Exif()
    exif[274] = 6
    im.save(path, "JPEG", exif=exif)
    data, disp = render_jpeg(path, 1600)
    assert (disp.width, disp.height) == (60, 40)
    assert Image.open(io.BytesIO(data)).size == (60, 40)
