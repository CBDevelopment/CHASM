from datetime import datetime
from pathlib import Path

import pytest

from chasm.data.names import (
    drawing_time,
    extract_date,
    get_file_by_date,
    sam_mask_name,
    selection_name,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("boul_neutl_fd_20170101_0330.jpg", "2017-01-01"),
        ("2017-01-01T03-30_SAMMask.npz", "2017-01-01"),
        ("DATA-boul_neutl_fd_20240101_0945.npz", "2024-01-01"),
        ("2017-05-06_x_20180910.jpg", "2017-05-06"),  # dashed wins even though 8 digits too
        ("20180910_then_2017-05-06.jpg", "2017-05-06"),  # ... even when the digits come first
        ("12345678.txt", "1234-56-78"),  # not validated as a real date (old behaviour)
        ("no_date_here.jpg", None),
        ("1234567.jpg", None),  # only 7 digits
        ("", None),
    ],
)
def test_extract_date(name: str, expected: str | None) -> None:
    assert extract_date(name) == expected


def test_extract_date_accepts_paths() -> None:
    assert extract_date(Path("drawings/2017/boul_neutl_fd_20170101_0330.jpg")) == "2017-01-01"


def test_extract_date_first_eight_digit_run_wins() -> None:
    assert extract_date("a_20170101_b_20180202.jpg") == "2017-01-01"


def test_get_file_by_date_matches_across_naming_schemes() -> None:
    candidates = ["2017-01-02T04-45_SAMMask.npz", "2017-01-01T03-30_SAMMask.npz"]
    assert (
        get_file_by_date("boul_neutl_fd_20170101_0330.jpg", candidates)
        == "2017-01-01T03-30_SAMMask.npz"
    )


def test_get_file_by_date_is_deterministic_for_duplicate_dates() -> None:
    """The old code returned whichever came first in directory order; we sort."""
    forward = ["b_2017-01-01.npz", "a_2017-01-01.npz"]
    assert get_file_by_date("20170101.jpg", forward) == "a_2017-01-01.npz"
    assert get_file_by_date("20170101.jpg", list(reversed(forward))) == "a_2017-01-01.npz"


def test_get_file_by_date_none_cases() -> None:
    assert get_file_by_date("nodate.jpg", ["2017-01-01.npz"]) is None
    assert get_file_by_date("20170101.jpg", ["2018-01-01.npz"]) is None
    assert get_file_by_date("20170101.jpg", []) is None


def test_get_file_by_date_ignores_directories_and_keeps_type() -> None:
    far = Path("2099-09-09") / "2018-02-02_mask.npz"  # a date in the folder must not match
    near = Path("x") / "2017-01-01_mask.npz"
    assert get_file_by_date("20170101.jpg", [far, near]) == near
    assert get_file_by_date("20990909.jpg", [far, near]) is None


def test_drawing_time() -> None:
    assert drawing_time("boul_neutl_fd_20170101_0330.jpg") == datetime(2017, 1, 1, 3, 30)
    assert drawing_time(Path("x/boul_neutl_fd_20240102_0600.jpg")) == datetime(2024, 1, 2, 6, 0)
    assert drawing_time("2017-01-01T03-30_SAMMask.npz") is None
    assert drawing_time("boul_neutl_fd_20171345_9999.jpg") is None  # impossible date


def test_selection_name() -> None:
    assert (
        selection_name("boul_neutl_fd_20240101_0945.jpg") == "DATA-boul_neutl_fd_20240101_0945.npz"
    )
    assert selection_name(Path("a/b/boul_neutl_fd_20170101_0330.jpeg")) == (
        "DATA-boul_neutl_fd_20170101_0330.npz"
    )


def test_sam_mask_name() -> None:
    assert sam_mask_name("boul_neutl_fd_20170101_0330.jpg") == "2017-01-01T03-30_SAMMask.npz"
    with pytest.raises(ValueError, match="No date and time"):
        sam_mask_name("random.jpg")


def test_is_image_by_extension_case_insensitive() -> None:
    from chasm.data.names import is_image

    assert is_image("a.PNG") and is_image(Path("x/b.jpeg")) and is_image("c.jpg")
    assert not is_image("notes.txt") and not is_image("a-SAM_masks.npz") and not is_image("png")


def test_is_sam_output_matches_only_our_cli_suffix() -> None:
    from chasm.data.names import is_sam_output

    assert is_sam_output("2017/a-SAM_masks.npz") and is_sam_output(Path("x") / "b-SAM_masks.npz")
    assert not is_sam_output("2017-01-01T03-30_SAMMask.npz")  # the Zenodo name
    assert not is_sam_output("status.json") and not is_sam_output("a-SAM_masks.npz.part")
