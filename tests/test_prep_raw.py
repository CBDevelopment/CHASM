"""`chasm prep sdo --raw`: synthetic sunpy maps (no network, no real data, no aiapy download)."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

pytest.importorskip("sunpy")
pytest.importorskip("astropy")

from astropy.io import fits
from sunpy.map import Map

from chasm.cli import app
from chasm.data.sdo import SdoDataset, read_fits, read_solar_scale
from chasm.prep import raw
from chasm.prep.errors import PrepError
from chasm.prep.sdo import DISK_RADIUS_PX

runner = CliRunner()
RAW = 600  # a raw-sized (> 512) synthetic frame
R_RAW = 240.0  # the Sun's radius in it, px (rsun_obs 960 arcsec at 4 arcsec/px)


def _meta(wavelength: int, *, crota2: float = 0.0, size: int = RAW) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "naxis1": size,
        "naxis2": size,
        "cdelt1": 4.0,
        "cdelt2": 4.0,
        "crpix1": size / 2 + 0.5 + 7.0,  # the Sun is off-centre in the raw frame
        "crpix2": size / 2 + 0.5 - 5.0,
        "crval1": 0.0,
        "crval2": 0.0,
        "ctype1": "HPLN-TAN",
        "ctype2": "HPLT-TAN",
        "cunit1": "arcsec",
        "cunit2": "arcsec",
        "crota2": crota2,
        "rsun_obs": 960.0,
        "dsun_obs": 1.471e11,
        "hgln_obs": 0.0,
        "hglt_obs": -3.7,
        "date-obs": "2022-01-07T08:34:09.34",
        "t_obs": "2022-01-07T08:34:10.34",
        "exptime": 2.0,
        "wavelnth": float(wavelength),
        "waveunit": "angstrom",
    }
    if wavelength == 6173:
        meta.update(telescop="SDO/HMI", instrume="HMI_COMBINED", bunit="Gauss")
    else:
        meta.update(telescop="SDO/AIA", instrume="AIA_3", detector="AIA")
    return meta


def _disk(meta: dict[str, Any], value: float = 100.0) -> np.ndarray:
    """A flat disk of the Sun's size at its (off-centre) position; one bright blob 3/4 north."""
    size = meta["naxis1"]
    cx, cy = meta["crpix1"] - 1, meta["crpix2"] - 1
    y, x = np.mgrid[:size, :size]
    data = np.where(np.hypot(x - cx, y - cy) < R_RAW, value, 0.0).astype(np.float32)
    data[int(cy + 0.5 * R_RAW) - 6 : int(cy + 0.5 * R_RAW) + 6, int(cx) - 6 : int(cx) + 6] = 400.0
    return data


def _raw_map(wavelength: int = 193, **kw: Any) -> Any:
    meta = _meta(wavelength, **kw)
    return Map(_disk(meta), meta)


def _write_raw(path: Path, wavelength: int = 193, **kw: Any) -> Path:
    raw.write_fits(_raw_map(wavelength, **kw), path)
    return path


def _measure(data: np.ndarray) -> tuple[float, float, float]:
    """Radius (from the area), and the centre x, y (0-based) of the bright disk."""
    on = data > 10
    y, x = np.nonzero(on)
    return float(np.sqrt(on.sum() / np.pi)), float(x.mean()), float(y.mean())


def test_prep_map_geometry_matches_the_published_frame() -> None:
    out = raw.prep_map(_raw_map(193))
    assert out.data.shape == (512, 512) and out.data.dtype == np.float32
    radius, cx, cy = _measure(out.data)
    assert radius == pytest.approx(DISK_RADIUS_PX, abs=1.0) == pytest.approx(232.73, abs=1.0)
    assert cx == pytest.approx(255.5, abs=1.0) and cy == pytest.approx(255.5, abs=1.0)
    assert out.meta["r_sun"] == pytest.approx(232.727, abs=0.01)
    assert out.meta["crpix1"] == pytest.approx(256.5) and out.meta["crpix2"] == pytest.approx(256.5)
    assert out.data.min() >= -1.0  # cubic ringing only, nothing outside the raw frame


def test_north_stays_up_and_rotated_maps_are_derotated() -> None:
    """The blob is on the north side: output rows above the centre (row 0 = south)."""
    for crota2 in (0.0, 180.0):
        meta = _meta(193, crota2=crota2)
        data = _disk(meta)
        if crota2:  # a 180 degree rotated instrument sees the same Sun upside down
            data = data[::-1, ::-1].copy()
            meta["crpix1"] = RAW + 1 - meta["crpix1"]
            meta["crpix2"] = RAW + 1 - meta["crpix2"]
        out = raw.prep_map(Map(data, meta)).data
        ys, xs = np.nonzero(out > 250)
        assert ys.mean() > 255.5 + 60, crota2
        assert abs(xs.mean() - 255.5) < 3, crota2


def test_aia_is_left_in_plain_dn_by_default() -> None:
    out = raw.convert_map(_raw_map(193))
    inside = out.data[250:260, 100:110]
    assert inside.mean() == pytest.approx(100.0, abs=1.0)  # not divided by the 2 s exposure
    assert out.meta["exptime"] == pytest.approx(2.0)


def test_hmi_off_limb_is_zero() -> None:
    meta = _meta(6173)
    out = raw.convert_map(Map(np.full((RAW, RAW), 5.0, np.float32), meta))
    assert out.data.shape == (512, 512)
    assert out.data[256, 256] == pytest.approx(5.0)
    assert out.data[256, 5] == 0.0 and out.data[5, 5] == 0.0
    assert out.data[256, int(255.5 - 0.9 * DISK_RADIUS_PX)] == pytest.approx(5.0)


def test_calibrate_divides_by_exposure_after_the_degradation_correction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aiapy.calibrate

    seen: list[object] = []

    def fake(smap: Any, *, correction_table: Any) -> Any:
        seen.append(correction_table)
        return smap / 0.5  # a degradation factor of 0.5

    monkeypatch.setattr(aiapy.calibrate, "correct_degradation", fake)
    out = raw.convert_map(_raw_map(193), calibrate=True, correction_table="TABLE")
    assert seen == ["TABLE"]
    assert out.data[250:260, 100:110].mean() == pytest.approx(100.0 / 0.5 / 2.0, abs=1.0)
    with pytest.raises(PrepError, match="correction table"):
        raw.convert_map(_raw_map(193), calibrate=True)
    # HMI is never calibrated
    hmi = Map(np.full((RAW, RAW), 5.0, np.float32), _meta(6173))
    assert raw.convert_map(hmi, calibrate=True).data[256, 256] == pytest.approx(5.0)


def test_unsupported_wavelength_is_an_error() -> None:
    with pytest.raises(PrepError, match="wavelength"):
        raw.convert_map(_raw_map(1600))


def test_written_file_reads_like_a_published_one(tmp_path: Path) -> None:
    src = _write_raw(tmp_path / "src" / "raw.fits")
    assert raw.image_size(src) == RAW and raw.is_raw(src)
    dst = raw.convert_file(src, tmp_path / "out" / "aia" / "2022" / "193" / "2022-01-07.fits")
    assert not list((tmp_path / "out").rglob("*.part"))
    assert raw.image_size(dst) == 512 and not raw.is_raw(dst)
    data = read_fits(dst)
    assert data.shape == (512, 512) and data.dtype == np.float32
    scale = read_solar_scale(dst)
    assert scale.size == 512 and scale.rsun_px == pytest.approx(232.727, abs=0.01)
    assert scale.rsun_obs == pytest.approx(960.0)
    radius, cx, cy = raw.disk_geometry(dst)
    assert radius == pytest.approx(232.727, abs=0.01) and (cx, cy) == (255.5, 255.5)
    with fits.open(dst, disable_image_compression=True) as hdus:
        assert hdus[1].header["ZCMPTYPE"] == "HCOMPRESS_1"  # like the Zenodo files


def test_convert_file_never_overwrites_its_source(tmp_path: Path) -> None:
    src = _write_raw(tmp_path / "raw.fits")
    before = src.read_bytes()
    with pytest.raises(PrepError, match="overwrite"):
        raw.convert_file(src, src)
    assert src.read_bytes() == before


def _tree(root: Path) -> Path:
    """data/aia with a raw 193 and 171, a prepared 171 on another day, and a junk file."""
    aia = root / "aia"
    _write_raw(aia / "2022" / "193" / "2022-01-07.fits", 193)
    _write_raw(aia / "2022" / "171" / "2022-01-07.fits", 171)
    prepared = _write_raw(aia / "2022" / "171" / "2022-01-08.fits", 171)
    raw.write_fits(raw.prep_map(_raw_map(171)), prepared)  # replace by a 512 px one
    (aia / "2022" / "171" / "2022-01-09.fits").write_bytes(b"not a fits file")
    return root


def test_plan_finds_raw_by_image_size(tmp_path: Path) -> None:
    src = _tree(tmp_path / "data")
    plan = raw.plan_raw(src, tmp_path / "out")
    assert [(j.date, j.wavelength) for j in plan.todo] == [
        ("2022-01-07", 171),
        ("2022-01-07", 193),
    ]
    assert (plan.found, plan.prepared) == (4, 1)
    assert list(plan.unreadable) == ["2022-01-09.fits"]
    assert plan.todo[0].output == tmp_path / "out" / "aia" / "2022" / "171" / "2022-01-07.fits"
    only = raw.plan_raw(src, tmp_path / "out", dates={"2022-01-08"})
    assert not only.todo and only.prepared == 1
    assert len(raw.plan_raw(src, tmp_path / "out", limit=1).todo) == 1
    assert not raw.plan_raw(src, tmp_path / "out", year=2019).todo


def test_plan_refuses_an_output_inside_the_source(tmp_path: Path) -> None:
    src = _tree(tmp_path / "data")
    for out in (src, src / "aia", src / "aia" / "2022"):
        with pytest.raises(PrepError, match="different folder"):
            raw.plan_raw(src, out)


def test_run_converts_skips_and_reports_failures(tmp_path: Path) -> None:
    src = _tree(tmp_path / "data")
    out = tmp_path / "out"
    plan = raw.plan_raw(src, out)
    bad = raw.RawJob("2022-01-10", 193, src / "aia" / "nope.fits", out / "x.fits")
    results = list(raw.run_raw([*plan.todo, bad]))
    assert [r.status for r in results] == ["done", "done", "failed"]
    assert results[2].error and "nope.fits" in results[2].error
    again = raw.plan_raw(src, out)
    assert not again.todo and len(again.skipped) == 2
    assert len(raw.plan_raw(src, out, force=True).todo) == 2
    ds = SdoDataset(out)
    assert read_fits(ds.aia_path("2022-01-07", 193)).shape == (512, 512)


# --------------------------------------------------------------------------------------- CLI


def _cli(*args: str) -> Any:
    return runner.invoke(app, ["prep", "sdo", *args])


def test_cli_raw_dry_run_json_and_real_run(tmp_path: Path) -> None:
    src = _tree(tmp_path / "data")
    out = tmp_path / "out"
    dry = _cli(str(src), "--raw", "-o", str(out), "--dry-run", "--json")
    doc = json.loads(dry.stdout)
    assert dry.exit_code == 0 and doc["command"] == "prep sdo"
    data = doc["data"]
    assert (data["raw"], data["found"], data["prepared"], data["toProcess"]) == (True, 4, 1, 2)
    assert data["plan"][0] == {"date": "2022-01-07", "output": "aia/2022/171/2022-01-07.fits"}
    assert not out.exists()

    real = _cli(str(src), "--raw", "-o", str(out), "--json")
    data = json.loads(real.stdout)["data"]
    assert real.exit_code == 0 and (data["done"], data["failed"]) == (2, 0)
    assert read_fits(out / "aia" / "2022" / "193" / "2022-01-07.fits").shape == (512, 512)
    # the originals are untouched and a second run has nothing left to do
    assert raw.image_size(src / "aia" / "2022" / "193" / "2022-01-07.fits") == RAW
    again = json.loads(_cli(str(src), "--raw", "-o", str(out), "--json").stdout)["data"]
    assert (again["toProcess"], again["skipped"]) == (0, 2)


def test_cli_raw_usage_errors(tmp_path: Path) -> None:
    src = _tree(tmp_path / "data")
    assert _cli(str(src), "--raw", "-o", str(src)).exit_code == 2
    assert _cli(str(src), "--calibrate", "-o", str(tmp_path / "o")).exit_code == 2
    table = tmp_path / "t.txt"
    table.write_text("x")
    assert _cli(str(src), "--raw", "--correction-table", str(table), "-o", "o").exit_code == 2
    assert _cli(str(tmp_path / "empty"), "--raw", "-o", str(tmp_path / "o")).exit_code == 2


def test_cli_raw_without_the_extra_is_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _tree(tmp_path / "data")
    import chasm.prep

    monkeypatch.setitem(sys.modules, "chasm.prep.raw", None)
    monkeypatch.delattr(chasm.prep, "raw")
    result = _cli(str(src), "--raw", "-o", str(tmp_path / "out"))
    assert result.exit_code == 1
    assert "uv sync --extra sdo" in result.stderr


def test_base_cli_never_imports_sunpy_or_aiapy() -> None:
    code = (
        "import sys, chasm.cli, chasm.commands.prep\n"
        "bad = [m for m in ('sunpy', 'aiapy', 'astropy') if m in sys.modules]\n"
        "assert not bad, bad"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
