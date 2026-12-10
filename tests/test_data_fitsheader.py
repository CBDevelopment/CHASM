"""Observation times read straight from FITS headers, without astropy."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from chasm.data.errors import DataError
from chasm.data.fitsheader import parse_fits_time, read_observation_time
from tests.dates_dataset import card, fits_bytes, header


def test_reads_the_image_header_of_a_compressed_style_file(tmp_path: Path) -> None:
    path = tmp_path / "a.fits"
    path.write_bytes(fits_bytes("2017-01-11T03:49:59.12Z"))
    assert read_observation_time(path) == datetime(2017, 1, 11, 3, 49, 59, 120000, tzinfo=UTC)


def test_skips_the_pixel_data_of_a_plain_image(tmp_path: Path) -> None:
    primary = header(
        card("SIMPLE", "T"), card("BITPIX", -32), card("NAXIS", 2), card("NAXIS1", 30),
        card("NAXIS2", 40),
    )  # fmt: skip
    data = b"\0" * (-(-30 * 40 * 4 // 2880) * 2880)
    ext = header(
        card("XTENSION", "IMAGE"), card("NAXIS", 0), card("DATE-OBS", "2022-05-01T00:00:00Z")
    )
    path = tmp_path / "a.fits"
    path.write_bytes(primary + data + ext)
    assert read_observation_time(path) == datetime(2022, 5, 1, tzinfo=UTC)


def test_tai_strings_are_ignored_in_favour_of_the_next_key(tmp_path: Path) -> None:
    path = tmp_path / "hmi.fits"
    path.write_bytes(
        fits_bytes(
            "garbage",
            (card("T_OBS", "2017.01.11_03:47:52_TAI"), card("T_REC", "2017-01-11T03:48:00Z")),
        )
    )
    assert read_observation_time(path) == datetime(2017, 1, 11, 3, 48, tzinfo=UTC)


def test_a_truncated_file_still_gives_its_time(tmp_path: Path) -> None:
    path = tmp_path / "a.fits"
    path.write_bytes(fits_bytes("2017-01-11T03:49:59Z")[: 2880 * 2 + 10])
    assert read_observation_time(path).hour == 3


@pytest.mark.parametrize("content", [b"", b"not a fits file at all", fits_bytes("never")])
def test_unreadable_or_timeless_files_raise_data_error(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "a.fits"
    path.write_bytes(content)
    with pytest.raises(DataError):
        read_observation_time(path)


def test_missing_file_raises_data_error(tmp_path: Path) -> None:
    with pytest.raises(DataError):
        read_observation_time(tmp_path / "nope.fits")


def test_parse_fits_time_formats() -> None:
    assert parse_fits_time("2017-01-11T03:49:59.12Z") is not None
    assert parse_fits_time("2017-01-11T03:49:59") is not None
    assert parse_fits_time("2017.01.11_03:47:52_TAI") is None
    assert parse_fits_time("") is None
