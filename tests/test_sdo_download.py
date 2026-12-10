"""`chasm sdo plan|download` and `chasm.jsoc`: a fake JSOC client, no network, no `drms` call."""

import json
import sys
import types
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import pytest
from typer.testing import CliRunner

from chasm import jsoc
from chasm.cli import app
from chasm.data.sdo import WAVELENGTHS
from chasm.jsoc import client as jsoc_client
from chasm.jsoc import fetch, plan

runner = CliRunner()
EMAIL = "canary.person@example.org"  # a made-up address: it must never reach any output
T0 = datetime(2017, 1, 1, 3, 30)


class FakeJsoc:
    """Answers queries from `offsets` (wavelength -> minutes from the requested time, None = no
    record) and 'exports' a small file. Counts every call."""

    def __init__(self, offsets: dict[int, float | None] | None = None, fail: str | None = None):
        self.offsets = offsets or {}
        self.fail = fail
        self.queries: list[str] = []
        self.exports: list[str] = []

    def _wavelength(self, dataset: str) -> int:
        return 6173 if dataset.startswith("hmi.") else int(dataset.split("][")[1].split("]")[0])

    def query(self, dataset: str, keys: Sequence[str]) -> list[dict[str, Any]]:
        self.queries.append(dataset)
        offset = self.offsets.get(self._wavelength(dataset), 0.0)
        if offset is None:
            return []
        stamp = dataset.split("[")[1].split("]")[0]
        when = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
        t_rec = (when + timedelta(minutes=offset)).strftime("%Y.%m.%d_%H:%M:%S_TAI")
        record: dict[str, Any] = {"T_REC": t_rec, "CDELT1": 0.6, "TELESCOP": "SDO/AIA"}
        record.update(CTYPE1="HPLN-TAN", DATE__OBS="")
        return [record]

    def export_fits(self, dataset: str, dest_dir: Path) -> Path:
        self.exports.append(dataset)
        if self.fail:
            raise RuntimeError(self.fail)
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / "export.fits"
        path.write_bytes(b"full-size " + dataset.encode())
        return path


@pytest.fixture
def injected(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, object]]]:
    """No real FITS or sunpy: header writing is recorded and conversion copies the file."""
    seen: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        fetch, "inject_header", lambda path, meta: seen.append((path.name, dict(meta)))
    )

    def convert(src: Path, dst: Path) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr(fetch, "default_converter", convert)
    monkeypatch.setattr(jsoc, "require_conversion_stack", lambda: None)
    return seen


def use(monkeypatch: pytest.MonkeyPatch, fake: FakeJsoc) -> list[str]:
    emails: list[str] = []

    def factory(email: str | None) -> FakeJsoc:
        emails.append(str(email))
        return fake

    monkeypatch.setattr("chasm.commands.sdo.make_client", factory)
    return emails


def dates_file(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "dates.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def base_args(tmp_path: Path, *lines: str) -> list[str]:
    return [
        "--dates", str(dates_file(tmp_path, *(lines or ("2017-01-01T03:30",)))),
        "--out", str(tmp_path / "sdo"),
        "--drawings", str(tmp_path / "no-drawings"),
    ]  # fmt: skip


# ------------------------------------------------------------------------------ pure rules


def test_queries_match_the_old_downloader() -> None:
    assert plan.dataset(T0, 171) == "aia.lev1_euv_12s[2017-01-01T03:30:00Z][171]{image}"
    assert plan.dataset(T0, 6173) == "hmi.M_720s[2017-01-01T03:30:00Z]{magnetogram}"
    with pytest.raises(jsoc.JsocError):
        plan.dataset(T0, 1600)


def test_jsoc_times_parse_in_both_spellings() -> None:
    assert plan.parse_jsoc_time("2017.01.01_03:36:00_TAI") == datetime(2017, 1, 1, 3, 36, 0)
    assert plan.parse_jsoc_time("2017-01-01T03:36:01.34Z") == datetime(2017, 1, 1, 3, 36, 1)
    assert plan.parse_jsoc_time("MISSING") is None


def test_tolerance_is_inclusive_and_the_closest_record_wins() -> None:
    def rec(t: str) -> dict[str, object]:
        return {"T_REC": t}

    near, far = rec("2017.01.01_03:40:00_TAI"), rec("2017.01.01_04:30:00_TAI")
    chosen, off = plan.pick_record([far, near], T0, 60)
    assert chosen is near and off == pytest.approx(10.0)
    assert plan.pick_record([far], T0, 60)[0] is far  # exactly 60 minutes: accepted
    missed, off = plan.pick_record([rec("2017.01.01_04:31:00_TAI")], T0, 60)
    assert missed is None and off == pytest.approx(61.0)
    assert plan.pick_record([], T0, 60) == (None, None)
    assert plan.pick_record([rec("garbage")], T0, 60) == (None, None)


def test_read_times_accepts_dates_times_comments_and_names_bad_lines(tmp_path: Path) -> None:
    path = tmp_path / "d.txt"
    path.write_bytes(b"\xef\xbb\xbf2017-01-02\r\n# c\r\n\r\n2017-01-01T04:15 # t\r\n")
    assert plan.read_times(path) == {"2017-01-02": None, "2017-01-01": datetime(2017, 1, 1, 4, 15)}
    path.write_text("2017-01-01\nnot a day\n2017-13-01\n", encoding="utf-8")
    with pytest.raises(jsoc.JsocError, match=r"line\(s\) \[2, 3\]"):
        plan.read_times(path)


def test_times_come_from_the_file_then_the_drawing_then_the_default(tmp_path: Path) -> None:
    drawings = tmp_path / "drawings" / "2017"
    drawings.mkdir(parents=True)
    for name in ("boul_neutl_fd_20170102_0545.jpg", "boul_neutl_fd_20170102_0300.jpg"):
        (drawings / name).write_bytes(b"x")
    days = dates_file(tmp_path, "2017-01-01T09:00", "2017-01-02", "2017-01-03", "2018-01-01")
    times = plan.resolve_times(
        days_file=days, year=2017, drawings_dir=tmp_path / "drawings", default_time="06:30"
    )
    assert times == {
        "2017-01-01": datetime(2017, 1, 1, 9, 0),
        "2017-01-02": datetime(2017, 1, 2, 3, 0),  # earliest drawing of the day
        "2017-01-03": datetime(2017, 1, 3, 6, 30),
    }
    only_year = plan.resolve_times(days_file=None, year=2017, drawings_dir=tmp_path / "drawings")
    assert list(only_year) == ["2017-01-02"]
    with pytest.raises(jsoc.JsocError, match="--dates FILE or --year"):
        plan.resolve_times(days_file=None, year=None, drawings_dir=tmp_path)
    with pytest.raises(jsoc.JsocError, match="No drawings of 2020"):
        plan.resolve_times(days_file=None, year=2020, drawings_dir=tmp_path / "drawings")


# ------------------------------------------------------------------------------ sdo plan


def test_plan_is_offline_and_lists_eight_queries_per_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(email: str | None) -> None:
        raise AssertionError("plan must not build a JSOC client")

    monkeypatch.setattr("chasm.commands.sdo.make_client", boom)
    result = runner.invoke(
        app, ["sdo", "plan", *base_args(tmp_path, "2017-01-01T03:30", "2017-01-02"), "--json"]
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["data"]
    assert data["days"] == 2 and data["maps"] == 16 and data["channels"] == list(WAVELENGTHS)
    assert data["estimatedRequests"] == 16 * jsoc.REQUESTS_PER_ITEM
    first = data["queries"][0]
    assert first["query"] == "aia.lev1_euv_12s[2017-01-01T03:30:00Z][94]{image}"
    assert first["output"] == "aia/2017/94/2017-01-01.fits"
    assert data["queries"][7]["query"] == "hmi.M_720s[2017-01-01T03:30:00Z]{magnetogram}"
    assert data["queries"][8]["query"].startswith("aia.lev1_euv_12s[2017-01-02T00:00:00Z]")
    assert "60 minutes" in data["toleranceRule"]


def test_plan_human_view_and_present_count(tmp_path: Path) -> None:
    out = tmp_path / "sdo" / "aia" / "2017" / "171"
    out.mkdir(parents=True)
    (out / "2017-01-01.fits").write_bytes(b"x")
    result = runner.invoke(app, ["sdo", "plan", *base_args(tmp_path), "--tolerance-minutes", "30"])
    assert result.exit_code == 0, result.output
    text = " ".join(result.stdout.split())  # rich wraps long lines
    assert "30 minutes" in text and "1 already in" in text and "7 to fetch" in text
    assert "chasm sdo download --dry-run" in text


def test_plan_usage_errors_exit_2_on_stderr(tmp_path: Path) -> None:
    for args in (["sdo", "plan"], ["sdo", "plan", "--dates", str(tmp_path / "missing.txt")]):
        result = runner.invoke(app, args)
        assert result.exit_code == 2, result.output
        assert result.stdout.strip() == "" and result.stderr.strip()
    bad = dates_file(tmp_path, "2017-01-01", "nope")
    result = runner.invoke(app, ["sdo", "plan", "--dates", str(bad)])
    assert result.exit_code == 2 and "line(s) [2]" in result.stderr


# ------------------------------------------------------------------------------ sdo download


def test_dry_run_contacts_nothing_and_needs_no_email(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeJsoc()
    emails = use(monkeypatch, fake)
    monkeypatch.delenv(jsoc.EMAIL_ENV, raising=False)
    result = runner.invoke(app, ["sdo", "download", *base_args(tmp_path), "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["data"]
    assert data["dryRun"] is True and data["toFetch"] == 8 and data["done"] == 0
    assert len(data["plan"]) == 8 and data["estimatedRequests"] == 24
    assert not emails and not fake.queries and not (tmp_path / "sdo").exists()


def test_a_real_run_needs_the_registered_email(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, injected: list[Any]
) -> None:
    fake = FakeJsoc()
    emails = use(monkeypatch, fake)
    monkeypatch.delenv(jsoc.EMAIL_ENV, raising=False)
    result = runner.invoke(app, ["sdo", "download", *base_args(tmp_path), "--yes"])
    assert result.exit_code == 2
    assert jsoc.EMAIL_ENV in result.stderr and result.stdout.strip() == ""
    result = runner.invoke(app, ["sdo", "download", *base_args(tmp_path), "--yes", "--email", "x"])
    assert result.exit_code == 2 and "does not look like" in result.stderr
    assert not emails and not fake.queries


def test_non_terminal_run_needs_yes_and_sends_nothing_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, injected: list[Any]
) -> None:
    fake = FakeJsoc()
    emails = use(monkeypatch, fake)
    monkeypatch.setenv(jsoc.EMAIL_ENV, EMAIL)
    result = runner.invoke(app, ["sdo", "download", *base_args(tmp_path)])
    assert result.exit_code == 1 and "pass --yes" in result.stderr
    assert "requests to JSOC" in " ".join(result.stdout.split())  # the estimate came first
    assert not emails and not fake.queries


@pytest.mark.usefixtures("interactive")
def test_confirmation_prompt_can_decline_or_accept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, injected: list[Any]
) -> None:
    fake = FakeJsoc()
    use(monkeypatch, fake)
    monkeypatch.setenv(jsoc.EMAIL_ENV, EMAIL)
    args = ["sdo", "download", *base_args(tmp_path)]
    declined = runner.invoke(app, args, input="n\n")
    assert declined.exit_code != 0 and not fake.queries
    accepted = runner.invoke(app, args, input="y\n")
    assert accepted.exit_code == 0, accepted.output
    assert len(fake.queries) == 8 and len(fake.exports) == 8


def test_download_writes_the_layout_skips_on_rerun_and_never_prints_the_email(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, injected: list[Any]
) -> None:
    fake = FakeJsoc()
    emails = use(monkeypatch, fake)
    monkeypatch.setenv(jsoc.EMAIL_ENV, EMAIL)
    args = ["sdo", "download", *base_args(tmp_path), "--yes", "--json", "-j", "3"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["data"]
    assert (data["done"], data["failed"], data["unavailable"]) == (8, 0, 0)
    out = tmp_path / "sdo"
    for wl in WAVELENGTHS:
        assert (out / "aia" / "2017" / str(wl) / "2017-01-01.fits").is_file()
    assert not (out / "full").exists() and not (out / ".jsoc-work").exists()
    # the header keys go in, the query-only T_REC does not
    names = {k for _, meta in injected for k in meta}
    assert "CDELT1" in names and "T_REC" not in names and "DATE__OBS" not in names
    assert emails == [EMAIL]  # the client got it; nothing else did
    assert EMAIL not in result.stdout and EMAIL not in result.stderr

    calls = len(fake.queries)
    again = runner.invoke(app, args)
    assert again.exit_code == 0 and json.loads(again.stdout)["data"]["toFetch"] == 0
    assert len(fake.queries) == calls  # nothing asked twice


def test_keep_full_keeps_the_original_and_reuses_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, injected: list[Any]
) -> None:
    fake = FakeJsoc()
    use(monkeypatch, fake)
    monkeypatch.setenv(jsoc.EMAIL_ENV, EMAIL)
    args = ["sdo", "download", *base_args(tmp_path), "--yes", "--keep-full", "--json"]
    assert runner.invoke(app, args).exit_code == 0
    out = tmp_path / "sdo"
    kept = out / "full" / "aia" / "2017" / "193" / "2017-01-01.fits"
    assert kept.read_bytes().startswith(b"full-size aia.lev1_euv_12s")
    (out / "aia" / "2017" / "193" / "2017-01-01.fits").unlink()  # lose only the 512 px map
    before = len(fake.exports)
    assert runner.invoke(app, args).exit_code == 0
    assert len(fake.exports) == before  # rebuilt from the kept original, no new download
    assert (out / "aia" / "2017" / "193" / "2017-01-01.fits").is_file()


def test_a_record_outside_the_tolerance_is_unavailable_and_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, injected: list[Any]
) -> None:
    fake = FakeJsoc({171: 61.0, 304: None})
    use(monkeypatch, fake)
    monkeypatch.setenv(jsoc.EMAIL_ENV, EMAIL)
    args = ["sdo", "download", *base_args(tmp_path), "--yes", "--json"]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    data = json.loads(result.stdout)["data"]
    assert data["done"] == 6 and data["unavailable"] == 2
    assert {(p["wavelength"], p["status"]) for p in data["problems"]} == {
        (171, "unavailable"),
        (304, "unavailable"),
    }
    assert "61.0 min away" in result.stderr
    assert len(fake.exports) == 6  # nothing was exported for the unavailable maps
    # a wider tolerance accepts the 61 minute record on the re-run (304 has no record at all)
    wider = runner.invoke(app, [*args, "--tolerance-minutes", "61"])
    assert json.loads(wider.stdout)["data"]["done"] == 1 and wider.exit_code == 1


def test_a_failing_export_is_reported_without_the_email(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, injected: list[Any]
) -> None:
    fake = FakeJsoc(fail=f"export refused for {EMAIL} \x1b[2J [/oops]")
    use(monkeypatch, fake)
    monkeypatch.setenv(jsoc.EMAIL_ENV, EMAIL)
    result = runner.invoke(app, ["sdo", "download", *base_args(tmp_path), "--yes", "--json"])
    assert result.exit_code == 1
    assert EMAIL not in result.stdout and EMAIL not in result.stderr
    assert "\x1b" not in result.stderr and json.loads(result.stdout)["data"]["failed"] == 8
    assert not (tmp_path / "sdo" / ".jsoc-work").exists()


def test_logs_never_carry_the_email(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, injected: list[Any], caplog: Any
) -> None:
    from chasm.secrets import redact

    fake = FakeJsoc(fail=f"refused for {EMAIL}")
    use(monkeypatch, fake)
    monkeypatch.setenv(jsoc.EMAIL_ENV, EMAIL)
    with caplog.at_level("DEBUG"):
        runner.invoke(app, ["sdo", "download", *base_args(tmp_path), "--yes", "--limit", "1"])
    assert EMAIL not in redact(caplog.text)  # what a handler prints goes through redact
    assert EMAIL not in " ".join(r.getMessage() for r in caplog.records if "refused" not in r.msg)


def test_limit_and_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, injected: list[Any]
) -> None:
    fake = FakeJsoc()
    use(monkeypatch, fake)
    monkeypatch.setenv(jsoc.EMAIL_ENV, EMAIL)
    args = [
        "sdo", "download", *base_args(tmp_path, "2017-01-01", "2017-01-02"),
        "--yes", "--limit", "1", "--json",
    ]  # fmt: skip
    data = json.loads(runner.invoke(app, args).stdout)["data"]
    assert data["days"] == 1 and data["done"] == 8
    forced = json.loads(runner.invoke(app, [*args, "--force"]).stdout)["data"]
    assert forced["done"] == 8 and len(fake.queries) == 16


def test_missing_extra_is_a_clean_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, FakeJsoc())
    monkeypatch.setenv(jsoc.EMAIL_ENV, EMAIL)

    def missing() -> None:
        raise jsoc.JsocError("Missing dependency (sunpy). Run: uv sync --extra jsoc")

    monkeypatch.setattr(jsoc, "require_conversion_stack", missing)
    result = runner.invoke(app, ["sdo", "download", *base_args(tmp_path), "--yes"])
    assert result.exit_code == 1 and "uv sync --extra jsoc" in result.stderr


# ------------------------------------------------------------------------------ drms adapter


def _fake_drms(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    calls: list[str] = []

    class Export:
        def download(self, directory: str) -> pd.DataFrame:
            path = Path(directory) / "aia.fits"
            path.write_bytes(b"fits")
            return pd.DataFrame({"record": ["r"], "download": [str(path)]})

    class Client:
        def __init__(self, email: str | None = None) -> None:
            calls.append("init")
            self.email = email

        def query(self, ds: str, key: str) -> pd.DataFrame:
            calls.append(f"query {ds} {key.split(',')[0]}")
            return pd.DataFrame({"T_REC": ["2017.01.01_03:30:00_TAI"], "CDELT1": [0.6]})

        def export(self, ds: str, n: int = 1) -> Export:
            calls.append(f"export {ds} n={n}")
            return Export()

    monkeypatch.setitem(sys.modules, "drms", types.SimpleNamespace(Client=Client))
    return calls


def test_the_drms_adapter_turns_frames_into_plain_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fake_drms(monkeypatch, tmp_path)
    client = jsoc.make_client(EMAIL)
    records = client.query(
        "aia.lev1_euv_12s[2017-01-01T03:30:00Z][171]{image}", ["T_REC", "CDELT1"]
    )
    assert records == [{"T_REC": "2017.01.01_03:30:00_TAI", "CDELT1": 0.6}]
    path = client.export_fits("aia.lev1_euv_12s[2017-01-01T03:30:00Z][171]{image}", tmp_path / "d")
    assert path.read_bytes() == b"fits"
    assert calls[0] == "init" and calls[-1].endswith("n=1")


def test_missing_drms_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "drms", None)
    with pytest.raises(jsoc.JsocError, match="uv sync --extra jsoc"):
        jsoc.make_client(EMAIL)


def test_email_check_never_echoes_the_value() -> None:
    for bad in ("", "   ", "not-an-address", "a b@c.d"):
        with pytest.raises(jsoc.JsocError) as info:
            jsoc.check_email(bad)
        assert bad.strip() not in str(info.value) or not bad.strip()
    assert jsoc.check_email(f"  {EMAIL} ") == EMAIL


def test_header_values_are_filtered() -> None:
    meta = jsoc_client.metadata_of(
        {"T_REC": "x", "CDELT1": 0.6, "CDELT2": float("nan"), "CTYPE1": "MISSING", "TELESCOP": ""}
    )
    assert meta == {"CDELT1": 0.6}


# ------------------------------------------------------------------------------ real conversion


def test_a_downloaded_map_equals_what_prep_sdo_raw_makes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real astropy/sunpy: the fake JSOC 'exports' a synthetic 600 px map whose header lacks the
    WCS keys; after the pipeline the 512 px file is identical to `raw.convert_file` of the same
    original."""
    pytest.importorskip("sunpy")
    pytest.importorskip("astropy")
    import numpy as np
    from astropy.io import fits

    from chasm.data.sdo import read_fits
    from chasm.prep import raw
    from tests.test_prep_raw import _write_raw

    original = _write_raw(tmp_path / "orig" / "171.fits", 171)
    with fits.open(original) as hdus:
        header = next(h.header for h in hdus if h.data is not None)
        wcs = {k: header[k] for k in ("CDELT1", "CRPIX1") if k in header}
    assert wcs

    class Real(FakeJsoc):
        def query(self, dataset: str, keys: Sequence[str]) -> list[dict[str, Any]]:
            return [{"T_REC": r["T_REC"]} for r in super().query(dataset, keys)]

        def export_fits(self, dataset: str, dest_dir: Path) -> Path:
            self.exports.append(dataset)
            dest_dir.mkdir(parents=True, exist_ok=True)
            target = dest_dir / "export.fits"
            target.write_bytes(original.read_bytes())
            return target

    fake = Real({wl: None for wl in WAVELENGTHS if wl != 171})
    use(monkeypatch, fake)
    monkeypatch.setenv(jsoc.EMAIL_ENV, EMAIL)
    result = runner.invoke(
        app, ["sdo", "download", *base_args(tmp_path), "--yes", "--keep-full", "--json"]
    )
    data = json.loads(result.stdout)["data"]
    assert (data["done"], data["unavailable"]) == (1, 7), result.output
    made = tmp_path / "sdo" / "aia" / "2017" / "171" / "2017-01-01.fits"
    assert raw.image_size(made) == 512
    reference = raw.convert_file(
        tmp_path / "sdo" / "full" / "aia" / "2017" / "171" / "2017-01-01.fits",
        tmp_path / "ref.fits",
    )
    assert np.array_equal(read_fits(made), read_fits(reference))
    # and the kept original is the 600 px export with the injected keys
    assert (
        raw.image_size(tmp_path / "sdo" / "full" / "aia" / "2017" / "171" / "2017-01-01.fits")
        == 600
    )


def test_inject_header_writes_keys_into_a_real_fits(tmp_path: Path) -> None:
    pytest.importorskip("astropy")
    import numpy as np
    from astropy.io import fits

    path = tmp_path / "x.fits"
    fits.PrimaryHDU(np.zeros((4, 4), dtype=np.float32)).writeto(path)
    fetch.inject_header(path, {"CDELT1": 0.6, "TELESCOP": "SDO/AIA", "CTYPE1": "MISSING"})
    header = fits.getheader(path)
    assert header["CDELT1"] == pytest.approx(0.6) and header["TELESCOP"] == "SDO/AIA"
    assert "CTYPE1" not in header


def test_group_is_help_when_bare() -> None:
    result = runner.invoke(app, ["sdo"])
    assert result.exit_code == 0 and "plan" in result.stdout and "download" in result.stdout
