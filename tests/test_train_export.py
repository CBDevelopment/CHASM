"""Models as safetensors + config.json: round trip, strict loading, loading by repo id."""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from chasm import hf  # noqa: E402
from chasm.cli import app  # noqa: E402
from chasm.train import compat, export  # noqa: E402
from tests.train_helpers import random_cube, tiny_model, tiny_params, write_old_style_model  # noqa: E402

runner = CliRunner()


def _forward(model: Any) -> Any:
    x = torch.from_numpy(random_cube(32, 8)).unsqueeze(0)
    with torch.no_grad():
        return model.eval()(x)


def test_round_trip_gives_identical_outputs_and_state(tmp_path: Path) -> None:
    model = tiny_model(seed=3)
    folder = export.save_model_dir(tmp_path / "m", model, tiny_params(), extra={"note": "t"})
    assert {p.name for p in folder.iterdir()} == {"config.json", "model.safetensors"}
    loaded = export.load_model_dir(folder)
    assert not loaded.training and (loaded.step, loaded.fade) == (2, False)
    assert torch.equal(_forward(loaded), _forward(model))
    # BatchNorm statistics and counters survive, aliases included
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key


def test_config_describes_the_input_and_the_stage(tmp_path: Path) -> None:
    folder = export.save_model_dir(tmp_path, tiny_model(), tiny_params())
    config = json.loads((folder / "config.json").read_text("utf-8"))
    assert config["format"] == "chasm-swpc-model" and config["step"] == 2
    assert config["input"]["channels"] == [94, 131, 171, 193, 211, 304, 335, 6173]
    assert config["params"]["dims"] == [8, 6, 4]


def test_file_inside_the_folder_works_too(tmp_path: Path) -> None:
    folder = export.save_model_dir(tmp_path, tiny_model(), tiny_params())
    assert export.load_model_dir(folder / "model.safetensors").step == 2
    assert export.load_model_dir(folder / "config.json").step == 2


def test_missing_and_foreign_configs_are_refused(tmp_path: Path) -> None:
    with pytest.raises(export.ModelDirError, match=r"needs config\.json"):
        export.load_model_dir(tmp_path)
    folder = export.save_model_dir(tmp_path / "m", tiny_model(), tiny_params())
    (folder / "config.json").write_text(json.dumps({"format": "other"}), "utf-8")
    with pytest.raises(export.ModelDirError, match="not a chasm-swpc-model"):
        export.load_model_dir(folder)


def test_a_wrong_weights_file_is_refused_strictly(tmp_path: Path) -> None:
    folder = export.save_model_dir(tmp_path / "m", tiny_model(), tiny_params())
    other = export.save_model_dir(tmp_path / "o", tiny_model(step=1), tiny_params())
    (folder / "model.safetensors").write_bytes((other / "model.safetensors").read_bytes())
    with pytest.raises(export.ModelDirError):
        export.load_model_dir(folder)


def test_load_model_picks_the_safetensors_kind(tmp_path: Path) -> None:
    folder = export.save_model_dir(tmp_path, tiny_model(), tiny_params())
    model, kind = export.load_model_any(folder)
    assert kind == "safetensors" and isinstance(model, torch.nn.Module)


def test_published_pickle_converts_and_matches(tmp_path: Path) -> None:
    """The maintainer path: published .pt -> safetensors folder -> same predictions."""
    source = tiny_model(seed=5)
    published = compat.load_published_model(write_old_style_model(tmp_path / "old.pt", source))
    folder = export.save_model_dir(tmp_path / "hf", published, tiny_params())
    assert torch.equal(_forward(export.load_model_dir(folder)), _forward(source))


def test_repo_id_detection() -> None:
    assert hf.repo_id_of(Path("chopbeck/chasm-swpc-1112")) == "chopbeck/chasm-swpc-1112"
    assert hf.repo_id_of(Path("a/b/c")) is None
    assert hf.repo_id_of(Path("model.pt")) is None
    assert hf.repo_id_of(Path.cwd() / "x" / "y") is None  # absolute


def test_existing_local_path_wins_over_repo_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "chopbeck").mkdir()
    (tmp_path / "chopbeck" / "m").mkdir()
    assert hf.repo_id_of(Path("chopbeck/m")) is None


def test_model_by_repo_id_resolves_through_the_hub_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = export.save_model_dir(tmp_path / "cache", tiny_model(), tiny_params())
    seen: list[str] = []

    def fetch(repo: str) -> Path:
        seen.append(repo)
        return folder

    monkeypatch.setattr("chasm.hf.models._snapshot", fetch)
    resolved = hf.resolve_model(Path("chopbeck/chasm-swpc-1112"))
    assert resolved == folder and seen == ["chopbeck/chasm-swpc-1112"]
    _model, kind = export.load_model_any(resolved)
    assert kind == "safetensors"


def test_train_eval_accepts_a_repo_id_and_fails_cleanly_when_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(repo: str) -> Path:
        raise hf.HubError(f"Cannot fetch model {repo}: ConnectionError")

    monkeypatch.setattr("chasm.hf.models._snapshot", offline)
    result = runner.invoke(
        app,
        ["train", "predict", "--model", "chopbeck/chasm-swpc-1112", "--data-dir", str(tmp_path)],
    )
    assert result.exit_code != 0


def test_eval_and_predict_accept_a_model_folder(tmp_path: Path) -> None:
    folder = export.save_model_dir(tmp_path / "m", tiny_model(), tiny_params())
    result = runner.invoke(
        app,
        [
            "train",
            "predict",
            "--model",
            str(folder),
            "--data-dir",
            str(tmp_path),
            "--dry-run",
            "--out",
            str(tmp_path / "p"),
        ],
    )
    assert "is a directory" not in result.output and "no such file" not in result.output
