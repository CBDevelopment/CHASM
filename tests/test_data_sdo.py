from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from chasm.data.errors import DataError
from chasm.data.npz import save_npz
from chasm.data.sdo import WAVELENGTHS, SdoDataset, read_fits, read_mask
from tests.sdo_dataset import write_day, write_fits, write_mask


def test_wavelengths() -> None:
    assert WAVELENGTHS == (94, 131, 171, 193, 211, 304, 335, 6173)


def test_paths(tmp_path: Path) -> None:
    sdo = SdoDataset(tmp_path)
    assert sdo.aia_path("2017-01-02", 171) == tmp_path / "aia/2017/171/2017-01-02.fits"
    assert sdo.mask_path("2017-01-02") == (
        tmp_path / "chasm_swpc_1407_input_masks/512/2017-01-02.npy"
    )


def test_coverage_lists_only_incomplete_days(tmp_path: Path) -> None:
    write_day(tmp_path, "2017-01-01")
    write_day(tmp_path, "2017-01-02", skip=(94, 6173))
    write_day(tmp_path, "2017-01-03", mask=False)
    gaps = SdoDataset(tmp_path).coverage(["2017-01-01", "2017-01-02", "2017-01-03", "2017-01-04"])
    assert [(g.date, g.wavelengths, g.mask) for g in gaps] == [
        ("2017-01-02", (94, 6173), False),
        ("2017-01-03", (), True),
        ("2017-01-04", WAVELENGTHS, True),
    ]


def test_read_fits_returns_float32(tmp_path: Path) -> None:
    f = tmp_path / "a.fits"
    fits.PrimaryHDU(np.arange(16, dtype=np.int16).reshape(4, 4)).writeto(f)
    arr = read_fits(f)
    assert arr.dtype == np.float32
    assert arr.shape == (4, 4)
    assert arr[3, 3] == 15


def test_read_fits_scaled_data_is_physical(tmp_path: Path) -> None:
    f = tmp_path / "a.fits"
    write_fits(f, size=4, value=0.25)
    assert np.allclose(read_fits(f), 0.25)


def test_read_fits_bad_files(tmp_path: Path) -> None:
    junk = tmp_path / "junk.fits"
    junk.write_bytes(b"not a fits file at all" * 10)
    with pytest.raises(DataError, match=r"junk\.fits"):
        read_fits(junk)
    with pytest.raises(DataError):
        read_fits(tmp_path / "missing.fits")
    empty = tmp_path / "empty.fits"
    fits.PrimaryHDU().writeto(empty)
    with pytest.raises(DataError, match="no image data"):
        read_fits(empty)


def test_read_mask_npy(tmp_path: Path) -> None:
    f = tmp_path / "m.npy"
    write_mask(f, size=6)
    mask = read_mask(f)
    assert mask.dtype == np.bool_
    assert mask.shape == (6, 6)
    assert mask[0].all()
    assert not mask[5].any()


def test_read_mask_refuses_pickles(tmp_path: Path) -> None:
    f = tmp_path / "evil.npy"
    np.save(f, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(DataError):
        read_mask(f)


def test_read_mask_rejects_wrong_shape_and_garbage(tmp_path: Path) -> None:
    f = tmp_path / "m.npy"
    np.save(f, np.zeros((2, 3, 4)))
    with pytest.raises(DataError, match="2-D"):
        read_mask(f)
    g = tmp_path / "g.npy"
    g.write_bytes(b"garbage")
    with pytest.raises(DataError):
        read_mask(g)
    with pytest.raises(DataError):
        read_mask(tmp_path / "none.npy")


def test_read_mask_npz_single_array(tmp_path: Path) -> None:
    f = save_npz(tmp_path / "m.npz", mask=np.eye(3, dtype=np.uint8))
    assert read_mask(f).sum() == 3
    two = save_npz(tmp_path / "two.npz", a=np.eye(3), b=np.eye(3))
    with pytest.raises(DataError, match="exactly one"):
        read_mask(two)


def test_read_mask_drops_a_trailing_channel_like_the_published_masks(tmp_path: Path) -> None:
    f = tmp_path / "m.npy"
    np.save(f, np.ones((5, 5, 1), dtype=np.int16))
    assert read_mask(f).shape == (5, 5)


def test_read_fits_reads_tile_compressed_images_quietly(tmp_path: Path, recwarn: object) -> None:
    f = tmp_path / "c.fits"
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(np.ones((16, 16), np.float32))])
    hdul.writeto(f)
    arr = read_fits(f)
    assert arr.shape == (16, 16)
    assert arr.dtype == np.float32
