"""`chasm prep dates`: the 1407 / 1112 / 971 lists from synthetic selections and FITS headers."""

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from chasm.cli import app
from chasm.data.dates import read_dates
from chasm.prep import dates as derive
from chasm.prep.errors import PrepError
from tests.dates_dataset import write_fits, write_maps, write_selection

runner = CliRunner()
HOUR = timedelta(minutes=59, seconds=54)


@pytest.fixture
def data(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    sel = root / "tool_selections"
    for date in ("2017-01-02", "2017-01-04", "2017-01-05", "2017-01-06", "2017-01-07"):
        write_maps(root, date)
    write_maps(root, "2017-01-03", skip=(335,))
    write_maps(root, "2017-01-08", hmi_offset=timedelta(hours=3))
    write_maps(root, "2019-02-02")
    write_maps(root, "2019-02-04")  # maps without a tool selection: not an annotated day
    write_maps(root, "2017-01-07", shift={171: HOUR})
    write_selection(sel, "2017-01-02")
    write_selection(sel, "2017-01-03")
    write_selection(sel, "2017-01-04", quality="Bad")
    write_selection(sel, "2017-01-05", sam=1, true=3)
    write_selection(sel, "2017-01-06", sam=4, true=3)
    write_selection(sel, "2017-01-07")
    write_selection(sel, "2017-01-08")
    write_selection(sel, "2019-02-02", flag=False)  # counts match, stored flag says otherwise
    write_selection(sel, "2019-02-03")  # no maps at all
    return root


def test_the_lists_follow_the_three_rules(data: Path) -> None:
    result = derive.survey(data)
    assert result.annotated[0] == "2017-01-02" and len(result.annotated) == 9
    assert result.lists["1407"] == [
        "2017-01-02", "2017-01-04", "2017-01-05", "2017-01-06", "2017-01-07", "2017-01-08",
        "2019-02-02",
    ]  # fmt: skip
    assert result.lists["1112"] == ["2017-01-02", "2017-01-07", "2017-01-08", "2019-02-02"]
    assert result.lists["971"] == ["2017-01-02", "2017-01-08", "2019-02-02"]
    assert result.quirks() == ["2019-02-02"]


def test_hmi_is_not_part_of_the_time_rule(data: Path) -> None:
    day = derive.survey(data).days["2017-01-08"]
    assert day.aia_spread == 0 and day.hmi_offset is not None
    assert day.hmi_offset > 3 * 3600 - 1


def test_the_first_pass_flag_rule_rejects_the_flag_quirk(data: Path) -> None:
    result = derive.survey(data, rule="flag")
    assert "2019-02-02" not in result.lists["1112"]
    assert result.days["2019-02-02"].rejected == "All Detected flag is False"


def test_max_spread_decides_what_is_shifted(data: Path) -> None:
    assert "2017-01-07" in derive.survey(data, max_spread=4000).lists["971"]


def test_the_funnel_counts_each_step_per_year(data: Path) -> None:
    rows = {r.year: r for r in derive.funnel(derive.survey(data))}
    assert (rows["2017"].annotated, rows["2017"].missing_wavelength) == (7, 1)
    assert (rows["2017"].d1407, rows["2017"].removed_quality, rows["2017"].d1112) == (6, 3, 3)
    assert (rows["2017"].removed_shift, rows["2017"].d971) == (1, 2)
    total = rows["all"]
    assert (total.annotated, total.missing_wavelength, total.d1407) == (9, 2, 7)
    assert (total.removed_quality, total.d1112, total.removed_shift, total.d971) == (3, 4, 1, 3)


def test_compare_names_every_difference_and_why(data: Path) -> None:
    (data / "chasm_swpc_1407_dates.txt").write_text("2017-01-02\n2017-01-03\n")
    (data / "chasm_swpc_971_dates.txt").write_text("2017-01-02\n2017-01-07\n")
    by_name = {c.name: c for c in derive.compare(derive.survey(data), data)}
    c1407 = by_name["1407"]
    assert c1407.identical is False and c1407.only_shipped == ("2017-01-03",)
    assert c1407.why["2017-01-03"] == "missing maps: 335"
    assert by_name["1112"].identical is None
    c971 = by_name["971"]
    assert c971.only_shipped == ("2017-01-07",) and c971.only_derived == (
        "2017-01-08",
        "2019-02-02",
    )
    assert "shifted" in c971.why["2017-01-07"] and "together" in c971.why["2017-01-08"]
    assert "HMI +180.0 min" in c971.why["2017-01-08"]


def test_the_bad_day_explanation_gives_the_counts(data: Path) -> None:
    (data / "chasm_swpc_1112_dates.txt").write_text("2017-01-05\n")
    c = next(c for c in derive.compare(derive.survey(data), data) if c.name == "1112")
    assert c.why["2017-01-05"].startswith("SAM detected 1 of 3 holes")


def test_unreadable_files_are_reported_not_fatal(data: Path) -> None:
    (data / "aia/2017/94/2017-01-02.fits").write_bytes(b"junk")
    (data / "tool_selections/2017/DATA-boul_neutl_fd_20170105_0350.npz").write_bytes(b"junk")
    result = derive.survey(data)
    assert set(result.problems) == {"2017-01-02", "2017-01-05"}
    assert "2017-01-02" in result.lists["1112"] and "2017-01-02" not in result.lists["971"]
    assert "2017-01-05" not in result.lists["1112"]


def test_no_tool_selections_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(PrepError):
        derive.survey(tmp_path)


def test_write_lists_is_atomic_and_sorted(data: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    paths = derive.write_lists(derive.survey(data), out)
    assert read_dates(paths["971"]) == ["2017-01-02", "2017-01-08", "2019-02-02"]
    assert sorted(p.name for p in out.iterdir()) == [
        "chasm_swpc_1112_dates.txt", "chasm_swpc_1407_dates.txt", "chasm_swpc_971_dates.txt",
    ]  # fmt: skip


def _run(data: Path, out: Path, *extra: str) -> Any:
    return runner.invoke(app, ["prep", "dates", "-d", str(data), "-o", str(out), *extra])


def test_cli_writes_the_lists_and_reports_the_funnel(data: Path, tmp_path: Path) -> None:
    result = _run(data, tmp_path / "out")
    assert result.exit_code == 0, result.output
    assert "Funnel" in result.output and "no shipped file" in result.output
    assert read_dates(tmp_path / "out" / "chasm_swpc_1112_dates.txt")[0] == "2017-01-02"


def test_cli_json_is_one_document_with_the_differences(data: Path, tmp_path: Path) -> None:
    (data / "chasm_swpc_971_dates.txt").write_text("2017-01-02\n2017-01-07\n")
    result = _run(data, tmp_path / "out", "--json", "--dry-run")
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    assert doc["command"] == "prep dates" and doc["schemaVersion"] == 1
    body = doc["data"]
    assert body["dryRun"] is True and body["total"]["d971"] == 3
    lists = {item["name"]: item for item in body["lists"]}
    assert lists["971"]["onlyShipped"] == ["2017-01-07"] and lists["971"]["file"] is None
    assert lists["971"]["identical"] is False and lists["1407"]["identical"] is None
    assert not (tmp_path / "out").exists()


def test_cli_strict_turns_a_difference_into_exit_1(data: Path, tmp_path: Path) -> None:
    (data / "chasm_swpc_971_dates.txt").write_text("2017-01-02\n")
    assert _run(data, tmp_path / "out").exit_code == 0
    strict = _run(data, tmp_path / "out", "--strict")
    assert strict.exit_code == 1
    assert "differ" in strict.stderr


def test_cli_problem_days_exit_1_with_the_problem_in_json(data: Path, tmp_path: Path) -> None:
    write_fits(data, "2017-01-02", 94, "no time here")
    result = _run(data, tmp_path / "out", "--json")
    assert result.exit_code == 1
    assert json.loads(result.stdout)["data"]["problems"][0]["date"] == "2017-01-02"


def test_cli_refuses_to_write_inside_the_data_folder(data: Path) -> None:
    result = _run(data, data / "dates")
    assert result.exit_code == 2 and result.stdout == ""
    assert not (data / "dates").exists()


def test_cli_without_selections_is_a_usage_error(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    result = _run(tmp_path / "d", tmp_path / "out")
    assert result.exit_code == 2 and result.stdout == ""
    assert "No tool selections" in result.stderr


def test_use_flag_option_changes_the_rule(data: Path, tmp_path: Path) -> None:
    result = _run(data, tmp_path / "out", "--use-flag", "--json", "--dry-run")
    body = json.loads(result.stdout)["data"]
    assert body["rule"] == "flag" and body["total"]["d1112"] == 3
    assert body["flagQuirks"] == ["2019-02-02"]
