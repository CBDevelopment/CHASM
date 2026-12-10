from pathlib import Path

import pytest

from chasm.data.dates import DATASETS, dates_file, read_dates, split_by_month, year_of
from chasm.data.errors import DataError


def test_datasets_and_file_names() -> None:
    assert DATASETS == ("971", "1112", "1407")
    assert dates_file("data", "1112") == Path("data") / "chasm_swpc_1112_dates.txt"


def test_unknown_dataset_is_an_error() -> None:
    with pytest.raises(DataError, match="Unknown dataset"):
        dates_file("data", "5")


def test_read_dates_tolerates_crlf_bom_blanks_spaces_and_sorts_and_dedupes(
    tmp_path: Path,
) -> None:
    f = tmp_path / "d.txt"
    f.write_bytes(b"\xef\xbb\xbf2017-01-03\r\n\r\n  2017-01-01 \r\n2017-01-03\r\n\t\r\n2016-12-31")
    assert read_dates(f) == ["2016-12-31", "2017-01-01", "2017-01-03"]


def test_real_looking_file_with_crlf(tmp_path: Path) -> None:
    f = tmp_path / "chasm_swpc_1112_dates.txt"
    f.write_bytes(b"2017-01-01\r\n2017-01-02\r\n2017-11-30\r\n2024-12-31\r\n")
    assert read_dates(f) == ["2017-01-01", "2017-01-02", "2017-11-30", "2024-12-31"]


def test_malformed_lines_report_numbers_never_contents(tmp_path: Path) -> None:
    f = tmp_path / "d.txt"
    f.write_text("2017-01-01\nSECRET-TOKEN\n\n2017-13-01\n20170101\n", encoding="utf-8")
    with pytest.raises(DataError) as info:
        read_dates(f)
    message = str(info.value)
    assert "line 2, 4, 5" in message
    assert "SECRET" not in message
    assert "2017-13-01" not in message


def test_many_bad_lines_are_summarised(tmp_path: Path) -> None:
    f = tmp_path / "d.txt"
    f.write_text("x\n" * 15, encoding="utf-8")
    with pytest.raises(DataError, match="and 5 more"):
        read_dates(f)


def test_missing_and_undecodable_files_raise_data_error(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="Cannot read"):
        read_dates(tmp_path / "nope.txt")
    bad = tmp_path / "bin.txt"
    bad.write_bytes(b"\xff\xfe\x00\x80\x81")
    with pytest.raises(DataError):
        read_dates(bad)


def test_empty_file_gives_no_dates(tmp_path: Path) -> None:
    f = tmp_path / "e.txt"
    f.write_text("\n\n", encoding="utf-8")
    assert read_dates(f) == []


def test_split_by_month_puts_november_and_december_in_test() -> None:
    days = ["2017-10-31", "2017-11-01", "2017-12-31", "2017-01-01", "2017-01-01", "2019-06-15"]
    train, test = split_by_month(days)
    assert train == ["2017-01-01", "2017-10-31", "2019-06-15"]
    assert test == ["2017-11-01", "2017-12-31"]
    assert not set(train) & set(test)


def test_year_of() -> None:
    assert year_of("2022-05-06") == 2022
