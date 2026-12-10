"""Tests for `chasm sam process-swpc` and the code behind it.

Tests that need `chasm.sam.segment` / `chasm.sam.model` skip themselves when the `ml` extra
(cv2, torch) isn't installed; the checkpoint/params tests and the early-exit CLI paths don't.
"""

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from rich.console import Console
from typer.testing import CliRunner

from chasm import sam
from chasm.cli import app
from chasm.commands import sam as sam_cmd
from chasm.sam.params import MaskParams

runner = CliRunner()


@pytest.fixture(autouse=True)
def wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop rich wrapping long tmp paths so output assertions are stable."""
    monkeypatch.setattr(sam_cmd, "console", Console(width=300))


# ---- helpers ---------------------------------------------------------------------------


def _touch_checkpoints(directory: Path, *names: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(b"not a real checkpoint")


def _write_png(path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.zeros((8, 8, 3), dtype=np.uint8))


class FakeGenerator:
    """Stands in for SamAutomaticMaskGenerator."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def generate(self, image: NDArray[np.uint8]) -> list[dict[str, Any]]:
        self.shapes.append(image.shape)
        return [
            {"segmentation": np.ones((8, 8), dtype=bool), "area": 64},
            {"segmentation": np.zeros((8, 8), dtype=bool), "area": 0},
        ]


@dataclass
class FakeModel:
    generator: FakeGenerator = field(default_factory=FakeGenerator)
    built: list[dict[str, Any]] = field(default_factory=list)


@pytest.fixture
def segment() -> ModuleType:
    pytest.importorskip("cv2")
    from chasm.sam import segment as module

    return module


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    """Replace the real model builder so no checkpoint is ever loaded."""
    pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from chasm.sam import model

    fake = FakeModel()

    def fake_build(
        checkpoint: Path, model_type: str, params: MaskParams, device: str
    ) -> FakeGenerator:
        fake.built.append(
            {"checkpoint": checkpoint, "model_type": model_type, "params": params, "device": device}
        )
        return fake.generator

    monkeypatch.setattr(model, "build_mask_generator", fake_build)
    return fake


@dataclass
class Workspace:
    ckpt_dir: Path
    drawings: Path
    out: Path

    def args(self, *extra: str) -> list[str]:
        return [
            "sam",
            "process-swpc",
            str(self.drawings),
            "-o",
            str(self.out),
            "--checkpoint-dir",
            str(self.ckpt_dir),
            *extra,
        ]


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """One checkpoint plus drawings in two year folders, a top-level jpg and a non-image."""
    ws = Workspace(tmp_path / "checkpoints", tmp_path / "drawings", tmp_path / "processed_data")
    _touch_checkpoints(ws.ckpt_dir, "sam_vit_b_01ec64.pth")
    _write_png(ws.drawings / "2017" / "a.png")
    _write_png(ws.drawings / "2018" / "b.PNG")
    _write_png(ws.drawings / "c.jpg")
    (ws.drawings / "notes.txt").write_text("not an image")
    return ws


# ---- checkpoints.py --------------------------------------------------------------------


def test_infer_model_type() -> None:
    assert sam.infer_model_type(Path("x/sam_vit_h_4b8939.pth")) == "vit_h"
    assert sam.infer_model_type(Path("sam_vit_b_01ec64.pth")) == "vit_b"


@pytest.mark.parametrize("name", ["model.pth", "sam_vit_b.pth", "sam_vit_b_01ec64.pt"])
def test_infer_model_type_rejects_unknown_names(name: str) -> None:
    with pytest.raises(sam.SamError, match="--model-type"):
        sam.infer_model_type(Path(name))


def test_find_local_checkpoint_single(tmp_path: Path) -> None:
    _touch_checkpoints(tmp_path, "sam_vit_b_01ec64.pth")
    assert sam.find_local_checkpoint(tmp_path).name == "sam_vit_b_01ec64.pth"


def test_find_local_checkpoint_none_suggests_download(tmp_path: Path) -> None:
    with pytest.raises(sam.SamError, match="chasm sam download"):
        sam.find_local_checkpoint(tmp_path)
    with pytest.raises(sam.SamError, match="chasm sam download"):
        sam.find_local_checkpoint(tmp_path / "missing")


def test_find_local_checkpoint_several_requires_a_choice(tmp_path: Path) -> None:
    _touch_checkpoints(tmp_path, "sam_vit_b_01ec64.pth", "sam_vit_h_4b8939.pth")
    with pytest.raises(sam.SamError, match="--checkpoint"):
        sam.find_local_checkpoint(tmp_path)


@pytest.mark.parametrize("name", ["vit_h", "h", "ViT-H"])
def test_find_local_checkpoint_by_key(tmp_path: Path, name: str) -> None:
    _touch_checkpoints(tmp_path, "sam_vit_b_01ec64.pth", "sam_vit_h_4b8939.pth")
    assert sam.find_local_checkpoint(tmp_path, name).name == "sam_vit_h_4b8939.pth"


def test_find_local_checkpoint_missing_key(tmp_path: Path) -> None:
    _touch_checkpoints(tmp_path, "sam_vit_b_01ec64.pth")
    with pytest.raises(sam.SamError, match="chasm sam download vit_l"):
        sam.find_local_checkpoint(tmp_path, "vit_l")


def test_find_local_checkpoint_explicit_file_ignores_directory(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere" / "sam_vit_l_0b3195.pth"
    _touch_checkpoints(elsewhere.parent, elsewhere.name)
    assert sam.find_local_checkpoint(tmp_path / "empty", str(elsewhere)) == elsewhere


# ---- params.py -------------------------------------------------------------------------


def test_mask_params_defaults_and_kwargs() -> None:
    params = MaskParams()
    assert params.as_kwargs() == {
        "points_per_side": 32,
        "pred_iou_thresh": 0.8,
        "stability_score_thresh": 0.8,
        "crop_n_layers": 1,
        "crop_n_points_downscale_factor": 2,
    }
    assert MaskParams(points_per_side=8).as_kwargs()["points_per_side"] == 8


def test_mask_params_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        MaskParams().points_per_side = 1  # type: ignore[misc]


# ---- segment.py ------------------------------------------------------------------------


def test_find_images(segment: ModuleType, workspace: Workspace) -> None:
    found = segment.find_images(workspace.drawings)
    assert [p.name for p in found] == ["a.png", "b.PNG", "c.jpg"]  # sorted by full path
    assert all(p.suffix.lower() in {".jpg", ".png"} for p in found)

    top_level = segment.find_images(workspace.drawings, recursive=False)
    assert [p.name for p in top_level] == ["c.jpg"]


def test_find_images_not_a_directory(segment: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(sam.SamError, match="not a directory"):
        segment.find_images(tmp_path / "nope")


def test_output_path_mirrors_layout(segment: ModuleType) -> None:
    root, out = Path("data/drawings"), Path("processed_data")
    nested = segment.output_path(root / "2017" / "a.png", root, out)
    assert nested == out / "2017" / "a-SAM_masks.npz"
    assert segment.output_path(root / "c.jpg", root, out) == out / "c-SAM_masks.npz"


def test_plan_skips_existing_unless_overwrite(segment: ModuleType, workspace: Workspace) -> None:
    images = segment.find_images(workspace.drawings)
    done = segment.output_path(images[0], workspace.drawings, workspace.out)
    done.parent.mkdir(parents=True)
    done.write_bytes(b"old")

    todo, skipped = segment.plan(images, workspace.drawings, workspace.out, overwrite=False)
    assert [img for img, _ in todo] == images[1:]
    assert [(r.image, r.status) for r in skipped] == [(images[0], "skipped")]

    todo, skipped = segment.plan(images, workspace.drawings, workspace.out, overwrite=True)
    assert len(todo) == len(images)
    assert skipped == []


def test_assign_devices_round_robin(segment: ModuleType) -> None:
    assert segment.assign_devices(["cuda:0", "cuda:1"], 4) == ["cuda:0", "cuda:1"] * 2
    assert segment.assign_devices(["cpu"], 3) == ["cpu"] * 3
    assert segment.assign_devices(["cuda:0", "cuda:1"], 1) == ["cuda:0"]


def test_save_masks_roundtrip_and_leaves_no_partial_file(
    segment: ModuleType, tmp_path: Path
) -> None:
    masks = FakeGenerator().generate(np.zeros((8, 8, 3), dtype=np.uint8))
    dest = tmp_path / "nested" / "dir" / "a-SAM_masks.npz"
    segment.save_masks(masks, dest)

    assert [p.name for p in dest.parent.iterdir()] == [dest.name]
    with np.load(dest, allow_pickle=True) as data:
        assert data.files == ["arr_0", "arr_1"]
        first = data["arr_0"].item()
    assert first["area"] == 64
    assert first["segmentation"].all()


def test_save_masks_is_atomic(
    segment: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(target: Any, **arrays: Any) -> None:
        target.write(b"half written")
        raise OSError("disk full")

    monkeypatch.setattr("chasm.data.npz.np.savez_compressed", boom)
    dest = tmp_path / "a-SAM_masks.npz"
    with pytest.raises(OSError, match="disk full"):
        segment.save_masks([{"area": 1}], dest)
    assert not dest.exists()  # a crash mid-write never leaves something that looks finished


def test_generate_masks_for_image(segment: ModuleType, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    image = tmp_path / "a.png"
    _write_png(image)
    gen = FakeGenerator()

    masks = segment.generate_masks_for_image(gen, image)

    assert len(masks) == 2
    assert gen.shapes == [(8, 8, 3)]  # converted to an RGB HxWx3 array


def test_generate_masks_for_unreadable_image(segment: ModuleType, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"garbage")
    gen = FakeGenerator()
    with pytest.raises(sam.SamError, match="Could not read image"):
        segment.generate_masks_for_image(gen, bad)
    assert gen.shapes == []


def test_run_in_process_reports_failures_and_continues(
    segment: ModuleType, fake_model: FakeModel, tmp_path: Path
) -> None:
    good_a, bad, good_b = tmp_path / "a.png", tmp_path / "b.png", tmp_path / "c.png"
    _write_png(good_a)
    bad.write_bytes(b"garbage")
    _write_png(good_b)
    out = tmp_path / "out"
    todo = [(p, out / f"{p.stem}-SAM_masks.npz") for p in (good_a, bad, good_b)]
    config = segment.WorkerConfig(Path("sam_vit_b_01ec64.pth"), "vit_b", MaskParams())

    results = list(segment.run(todo, config, ["cpu"], workers=1))

    assert [(r.image.name, r.status) for r in results] == [
        ("a.png", "done"),
        ("b.png", "failed"),
        ("c.png", "done"),
    ]
    assert "Could not read image" in (results[1].error or "")
    assert results[0].error is None
    assert sorted(p.name for p in out.iterdir()) == ["a-SAM_masks.npz", "c-SAM_masks.npz"]
    assert len(fake_model.built) == 1  # one model for the whole in-process run
    assert fake_model.built[0]["device"] == "cpu"


@pytest.mark.parametrize(("workers", "devices"), [(0, ["cpu"]), (1, [])])
def test_run_rejects_bad_worker_setup(
    segment: ModuleType, workers: int, devices: list[str]
) -> None:
    config = segment.WorkerConfig(Path("sam_vit_b_01ec64.pth"), "vit_b", MaskParams())
    with pytest.raises(sam.SamError, match="at least one worker"):
        list(segment.run([], config, devices, workers=workers))


# ---- chasm sam process-swpc ------------------------------------------------------------


def test_cli_no_checkpoint_suggests_download(tmp_path: Path) -> None:
    drawings = tmp_path / "drawings"
    drawings.mkdir()
    result = runner.invoke(
        app,
        ["sam", "process-swpc", str(drawings), "--checkpoint-dir", str(tmp_path / "none")],
    )
    assert result.exit_code == 1
    assert "chasm sam download" in result.output


def test_cli_several_checkpoints_requires_a_choice(tmp_path: Path) -> None:
    drawings = tmp_path / "drawings"
    drawings.mkdir()
    ckpts = tmp_path / "checkpoints"
    _touch_checkpoints(ckpts, "sam_vit_b_01ec64.pth", "sam_vit_h_4b8939.pth")
    result = runner.invoke(
        app, ["sam", "process-swpc", str(drawings), "--checkpoint-dir", str(ckpts)]
    )
    assert result.exit_code == 1
    assert "--checkpoint" in result.output


def test_cli_missing_input_dir_is_a_usage_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["sam", "process-swpc", str(tmp_path / "nope")])
    assert result.exit_code == 2


def test_cli_dry_run_lists_work_and_writes_nothing(
    workspace: Workspace, fake_model: FakeModel
) -> None:
    result = runner.invoke(app, workspace.args("--dry-run"))
    assert result.exit_code == 0, result.output
    assert "3 image(s) found: 3 to process, 0 already done" in result.output
    assert "a-SAM_masks.npz" in result.output
    assert "b-SAM_masks.npz" in result.output
    assert not workspace.out.exists()
    assert fake_model.built == []  # dry-run never loads the model


def test_cli_end_to_end_mirrors_subfolders(workspace: Workspace, fake_model: FakeModel) -> None:
    result = runner.invoke(app, workspace.args("-d", "cpu"))
    assert result.exit_code == 0, result.output
    assert sorted(
        p.relative_to(workspace.out).as_posix() for p in workspace.out.rglob("*.npz")
    ) == [
        "2017/a-SAM_masks.npz",
        "2018/b-SAM_masks.npz",
        "c-SAM_masks.npz",
    ]
    assert len(fake_model.generator.shapes) == 3
    [built] = fake_model.built
    assert built["checkpoint"].name == "sam_vit_b_01ec64.pth"
    assert built["model_type"] == "vit_b"  # inferred from the file name
    assert built["device"] == "cpu"
    assert built["params"] == MaskParams()
    with np.load(workspace.out / "2017" / "a-SAM_masks.npz", allow_pickle=True) as data:
        assert data["arr_0"].item()["area"] == 64


def test_cli_no_recursive_only_top_level(workspace: Workspace, fake_model: FakeModel) -> None:
    result = runner.invoke(app, workspace.args("--no-recursive"))
    assert result.exit_code == 0, result.output
    assert [p.name for p in workspace.out.rglob("*.npz")] == ["c-SAM_masks.npz"]


def test_cli_skips_existing_outputs_and_overwrite_redoes_them(
    workspace: Workspace, fake_model: FakeModel
) -> None:
    existing = workspace.out / "2017" / "a-SAM_masks.npz"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"sentinel")

    result = runner.invoke(app, workspace.args())
    assert result.exit_code == 0, result.output
    assert "2 to process, 1 already done" in result.output
    assert existing.read_bytes() == b"sentinel"
    assert len(fake_model.generator.shapes) == 2

    result = runner.invoke(app, workspace.args("--overwrite"))
    assert result.exit_code == 0, result.output
    assert existing.read_bytes() != b"sentinel"
    assert len(fake_model.generator.shapes) == 2 + 3


def test_cli_failed_image_exits_1_but_processes_the_rest(
    workspace: Workspace, fake_model: FakeModel
) -> None:
    (workspace.drawings / "2018" / "b.PNG").write_bytes(b"garbage")
    result = runner.invoke(app, workspace.args())
    assert result.exit_code == 1
    assert "1 image(s) failed" in result.output
    assert "Could not read image" in result.output
    assert (workspace.out / "2017" / "a-SAM_masks.npz").is_file()
    assert (workspace.out / "c-SAM_masks.npz").is_file()
    assert not (workspace.out / "2018" / "b-SAM_masks.npz").exists()


def test_cli_env_vars_reach_mask_params(workspace: Workspace, fake_model: FakeModel) -> None:
    env = {
        "CHASM_SAM_POINTS_PER_SIDE": "7",
        "CHASM_SAM_PRED_IOU_THRESH": "0.5",
        "CHASM_SAM_STABILITY_SCORE_THRESH": "0.6",
        "CHASM_SAM_CROP_N_LAYERS": "0",
        "CHASM_SAM_CROP_N_POINTS_DOWNSCALE_FACTOR": "3",
    }
    result = runner.invoke(app, workspace.args(), env=env)
    assert result.exit_code == 0, result.output
    assert fake_model.built[0]["params"] == MaskParams(7, 0.5, 0.6, 0, 3)


def test_cli_option_beats_env_var(workspace: Workspace, fake_model: FakeModel) -> None:
    result = runner.invoke(
        app,
        workspace.args("--points-per-side", "9"),
        env={"CHASM_SAM_POINTS_PER_SIDE": "7"},
    )
    assert result.exit_code == 0, result.output
    assert fake_model.built[0]["params"].points_per_side == 9


def test_cli_checkpoint_by_name_and_model_type_override(
    workspace: Workspace, fake_model: FakeModel
) -> None:
    _touch_checkpoints(workspace.ckpt_dir, "sam_vit_l_0b3195.pth")
    result = runner.invoke(app, workspace.args("-c", "vit_l"))
    assert result.exit_code == 0, result.output
    assert fake_model.built[0]["checkpoint"].name == "sam_vit_l_0b3195.pth"
    assert fake_model.built[0]["model_type"] == "vit_l"

    fake_model.built.clear()
    result = runner.invoke(
        app, workspace.args("-c", "vit_l", "--model-type", "vit_h", "--overwrite")
    )
    assert result.exit_code == 0, result.output
    assert fake_model.built[0]["model_type"] == "vit_h"


# ---- --year / --limit -------------------------------------------------------------------


def test_year_processes_only_that_folder_and_keeps_the_prefix(
    workspace: Workspace, fake_model: FakeModel
) -> None:
    result = runner.invoke(app, workspace.args("--year", "2018", "-d", "cpu"))
    assert result.exit_code == 0, result.output
    assert [p.relative_to(workspace.out).as_posix() for p in workspace.out.rglob("*.npz")] == [
        "2018/b-SAM_masks.npz"
    ]


def test_year_dry_run_plan_in_json(workspace: Workspace, fake_model: FakeModel) -> None:
    result = runner.invoke(app, workspace.args("--year", "2017", "--dry-run", "--json"))
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)["data"]
    assert data["year"] == "2017"
    assert data["plan"] == [{"image": "2017/a.png", "output": "2017/a-SAM_masks.npz"}]


def test_missing_year_exits_2_and_lists_available_years(
    workspace: Workspace, fake_model: FakeModel
) -> None:
    result = runner.invoke(app, workspace.args("--year", "2019"))
    assert result.exit_code == 2
    assert "2017, 2018" in result.output and "2019" in result.output
    assert fake_model.built == []


@pytest.mark.parametrize("bad", ["17", "2017/..", "abcd", "../2017"])
def test_malformed_year_exits_2(workspace: Workspace, bad: str) -> None:
    result = runner.invoke(app, workspace.args("--year", bad))
    assert result.exit_code == 2
    assert "four-digit year" in result.output


def test_limit_caps_the_work_after_skipping_finished_images(
    workspace: Workspace, fake_model: FakeModel
) -> None:
    done = workspace.out / "2017" / "a-SAM_masks.npz"
    done.parent.mkdir(parents=True)
    done.write_bytes(b"sentinel")
    result = runner.invoke(app, workspace.args("--limit", "1", "-d", "cpu"))
    assert result.exit_code == 0, result.output
    assert "1 to process, 1 already done" in result.output  # 2 pending, capped to 1
    assert len(fake_model.generator.shapes) == 1


def test_limit_must_be_positive(workspace: Workspace) -> None:
    assert runner.invoke(app, workspace.args("--limit", "0")).exit_code == 2
