"""`chasm gui` command (SCR-22, DAT-21, ERR-09)."""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from chasm.cli import app
from tests.gui_dataset import Dataset, make_dataset

runner = CliRunner()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


def flags(ds: Dataset) -> list[str]:
    return [
        "gui",
        "--drawings", str(ds.drawings),
        "--sam-masks", str(ds.sam_masks),
        "--save-dir", str(ds.save_dir),
        "--no-browser",
    ]  # fmt: skip


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Replace uvicorn so nothing blocks; records the configs `serve` was called with."""
    calls: list[Any] = []
    monkeypatch.setattr("chasm.gui.app.serve", lambda config: calls.append(config))
    return calls


def test_help_lists_options() -> None:
    r = runner.invoke(app, ["gui", "--help"])
    assert r.exit_code == 0
    for flag in ("--drawings", "--sam-masks", "--save-dir", "--port", "--no-browser",
                 "--min-area", "--max-area", "--host", "--json"):  # fmt: skip
        assert flag in r.stdout


def test_download_flag_absent() -> None:
    """DAT-21: use `chasm zenodo download` instead."""
    r = runner.invoke(app, ["gui", "--help"])
    assert "--download" not in r.stdout


def test_starts_and_prints_url(ds: Dataset, served: list[Any]) -> None:
    r = runner.invoke(app, [*flags(ds), "--port", "0"])
    assert r.exit_code == 0, r.output
    assert "3 drawing(s), 1 already done" in r.stdout and "http://localhost:" in r.stdout
    (config,) = served
    assert config.port > 0 and config.area.min_area == 5000


def test_area_flags_reach_the_config(ds: Dataset, served: list[Any]) -> None:
    """DAT-05: --min-area/--max-area override the one filter."""
    r = runner.invoke(app, [*flags(ds), "--port", "0", "--min-area", "100", "--max-area", "9000"])
    assert r.exit_code == 0
    assert (served[0].area.min_area, served[0].area.max_area) == (100, 9000)


def test_json_startup_record(ds: Dataset, served: list[Any]) -> None:
    r = runner.invoke(app, [*flags(ds), "--port", "0", "--json"])
    assert r.exit_code == 0, r.output
    doc = json.loads(r.stdout)
    assert doc["command"] == "gui" and doc["schemaVersion"] == 1
    d = doc["data"]
    assert d["drawings"] == 3 and d["annotated"] == 1 and d["url"].startswith("http://localhost:")
    assert isinstance(d["staticBuilt"], bool) and d["port"] > 0


def test_refuses_non_loopback_host(ds: Dataset, served: list[Any]) -> None:
    r = runner.invoke(app, [*flags(ds), "--host", "0.0.0.0"])
    assert r.exit_code == 2 and "Refusing to listen" in r.output and not served
    ok = runner.invoke(app, [*flags(ds), "--host", "0.0.0.0", "--allow-remote", "--port", "0"])
    assert ok.exit_code == 0 and served


def test_missing_folders_is_usage_error(tmp_path: Path, served: list[Any]) -> None:
    """Bare `chasm gui` in a folder with no data: an explanation, not a hang."""
    r = runner.invoke(app, ["gui", "--drawings", str(tmp_path / "nope")])
    assert r.exit_code == 2 and "Drawings folder not found" in r.output and not served


def test_min_greater_than_max(ds: Dataset, served: list[Any]) -> None:
    r = runner.invoke(app, [*flags(ds), "--min-area", "10", "--max-area", "5"])
    assert r.exit_code == 2 and "--min-area" in r.output


def test_missing_static_bundle_message(ds: Dataset, served: list[Any]) -> None:
    """ERR-09: a clear warning that only the placeholder page is served."""
    r = runner.invoke(app, [*flags(ds), "--port", "0"])
    assert r.exit_code == 0
    from chasm.gui.config import STATIC_DIR

    if not (STATIC_DIR / "index.html").is_file():
        assert "bundle is missing" in r.output


def test_port_in_use(ds: Dataset, served: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("chasm.gui.app.port_in_use", lambda host, port: True)
    r = runner.invoke(app, [*flags(ds), "--port", "9"])
    assert r.exit_code == 2 and "already in use" in r.output and not served


def test_serve_runs_uvicorn_on_the_config(ds: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    """`serve` binds exactly the configured host/port (uvicorn itself is mocked)."""
    import uvicorn

    from chasm.gui.app import serve
    from chasm.gui.config import GuiConfig

    seen: dict[str, Any] = {}
    monkeypatch.setattr(uvicorn, "run", lambda application, **kw: seen.update(kw))
    serve(GuiConfig(ds.drawings, ds.sam_masks, ds.save_dir, port=4321))
    assert seen["host"] == "127.0.0.1" and seen["port"] == 4321


def test_env_vars_supply_paths(
    ds: Dataset, served: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHASM_GUI_DRAWINGS", str(ds.drawings))
    monkeypatch.setenv("CHASM_GUI_SAM_MASKS", str(ds.sam_masks))
    monkeypatch.setenv("CHASM_GUI_SAVE_DIR", str(ds.save_dir))
    r = runner.invoke(app, ["gui", "--no-browser", "--port", "0"])
    assert r.exit_code == 0 and served[0].drawings == ds.drawings


def test_default_save_dir_is_not_the_zenodo_download() -> None:
    """Annotations never default into `data/` (the downloaded Zenodo files)."""
    from chasm.commands.gui import DEFAULT_SAVE
    from chasm.gui.config import GuiConfig

    assert GuiConfig().save_dir == DEFAULT_SAVE == Path("processed_data/tool_selections")
    assert "data" not in DEFAULT_SAVE.parts


def test_data_dir_sets_drawings_and_masks(ds: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--data-dir` points both inputs at <dir>/drawings and <dir>/sam_masks; flags still win."""
    seen: dict[str, Path] = {}

    def fake_serve(config: Any, *a: Any, **k: Any) -> None:
        seen["drawings"], seen["sam_masks"] = config.drawings, config.sam_masks

    monkeypatch.setattr("chasm.gui.app.serve", fake_serve)
    root = ds.drawings.parent
    result = runner.invoke(
        app,
        [
            "gui",
            "--data-dir",
            str(root),
            "--save-dir",
            str(root.parent / "saved_selections"),
            "--port",
            "0",
            "--no-browser",
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen == {"drawings": ds.drawings, "sam_masks": ds.sam_masks}

    other = root / "other"
    other.mkdir()
    result = runner.invoke(
        app,
        [
            "gui",
            "--data-dir",
            str(root),
            "--drawings",
            str(other),
            "--save-dir",
            str(root.parent / "saved_selections"),
            "--port",
            "0",
            "--no-browser",
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen == {"drawings": other, "sam_masks": ds.sam_masks}  # explicit flag wins
