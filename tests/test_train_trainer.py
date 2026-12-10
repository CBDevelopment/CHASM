import json
from pathlib import Path

import numpy as np
import pytest

from chasm.data.sdo import SdoDataset
from chasm.train.params import TrainParams
from tests.train_data import build

torch = pytest.importorskip("torch")
from chasm.train import compat  # noqa: E402
from chasm.train import trainer as tr  # noqa: E402
from chasm.train.days import DayStore  # noqa: E402


def tiny(seed: int | None = 1, **kw: object) -> TrainParams:
    """Stages 8 fixed, 16 fade, 16 fixed; one or two epochs of batch 1 each."""
    base: dict[str, object] = {
        "dims": (8, 6),
        "convs": (2, 2),
        "max_resolution": 16,
        "batch_base": 4,
        "epochs_base": 16,
        "epochs_cap": 2,
        "seed": seed,
    }
    return TrainParams(**{**base, **kw})  # type: ignore[arg-type]


@pytest.fixture
def world(tmp_path: Path) -> tuple[DayStore, list[str], Path]:
    root, cubes = tmp_path / "data", tmp_path / "cubes"
    days = build(root, cubes)[:4]
    return DayStore(SdoDataset(root), cubes), days, tmp_path


def make(
    world: tuple[DayStore, list[str], Path],
    out: str = "run",
    params: TrainParams | None = None,
    **kw: object,
) -> tr.Trainer:
    store, days, tmp = world
    return tr.Trainer(params or tiny(), store, days, tmp / out, **kw)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------- schedule


def test_schedule_table_is_the_papers_table_13() -> None:
    p = TrainParams()
    assert [p.batch_size(r) for r in p.resolutions] == [64, 32, 16, 8, 4, 2, 1]
    assert [p.epochs(r) for r in p.resolutions] == [100, 100, 100, 80, 40, 20, 10]
    stages = p.stages()
    assert len(stages) == 13
    assert [(s.resolution, s.fade) for s in stages[:5]] == [
        (8, False),
        (16, True),
        (16, False),
        (32, True),
        (32, False),
    ]
    assert [s.index for s in stages] == list(range(13))


def test_lowering_max_resolution_keeps_the_paper_batches_and_epochs() -> None:
    p = TrainParams().truncated(64)
    assert p.resolutions == [8, 16, 32, 64]
    assert [p.batch_size(r) for r in p.resolutions] == [64, 32, 16, 8]
    assert [p.epochs(r) for r in p.resolutions] == [100, 100, 100, 80]
    assert len(p.stages()) == 7
    with pytest.raises(ValueError):
        TrainParams().truncated(48)


def test_fade_in_alpha_ramps_linearly_from_zero_to_one() -> None:
    epochs, batches = 4, 5
    ramps = [tr.alpha_ramp(e, epochs, batches) for e in range(epochs)]
    flat = np.concatenate(ramps)
    assert flat[0] == 0.0 and flat[-1] == pytest.approx(1.0)
    assert (np.diff(flat) >= 0).all()
    assert ramps[1][0] == pytest.approx(0.25) and ramps[0][-1] == pytest.approx(0.25)
    assert tr.alpha_ramp(0, 1, 1).tolist() == [0.0]  # one epoch, one batch: no crash


# ---------------------------------------------------------------------------- the loss


def test_loss_weighting_matches_a_reference_computation() -> None:
    pred = torch.tensor([[[[0.9, 0.2], [0.6, 0.1]]]])
    y = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    norm = 0.25
    got = tr.weighted_bce(pred, y, norm).item()
    p, t = pred.numpy().ravel().astype(np.float64), y.numpy().ravel().astype(np.float64)
    bce = -(t * np.log(p) + (1 - t) * np.log(1 - p))
    want = np.mean(bce * t + bce * (1 - t) * norm)
    assert got == pytest.approx(float(want), rel=1e-6)
    # negatives are weighted by norm, positives are not
    assert tr.weighted_bce(pred, y, 0.0).item() == pytest.approx(float(np.mean(bce * t)), rel=1e-6)


# ---------------------------------------------------------------------------- a full run


def test_full_tiny_run_through_every_stage(world: tuple[DayStore, list[str], Path]) -> None:
    seen: list[str] = []
    runner = make(world, progress=lambda e: seen.append(e.kind))
    result = runner.run()
    out = result.out_dir
    assert [(r.resolution, r.fade) for r in result.stages] == [(8, False), (16, True), (16, False)]
    assert [r.epochs for r in result.stages] == [2, 1, 1]
    assert all(np.isfinite(r.epoch_losses).all() and r.iterations > 0 for r in result.stages)
    assert {"warm", "stage_start", "iteration", "epoch", "stage_end"} <= set(seen)
    # only the latest stage checkpoint is kept, plus the final model and run.json
    assert sorted(p.name for p in out.iterdir()) == [
        "ch_0016_non-fade_model.pt",
        "final_model.pt",
        "run.json",
    ]
    final = compat.load_checkpoint(result.final_model)
    assert final.step == 1 and not final.fade
    info = json.loads((out / "run.json").read_text())
    assert info["status"] == "completed" and info["seed"] == 1 and info["seedFixed"] is True
    assert info["days"]["used"] == runner.days and info["totalStages"] == 3
    assert [s["name"] for s in info["stages"]] == ["0008_fixed", "0016_fade", "0016_fixed"]
    assert set(info["versions"]) >= {"python", "torch", "numpy"}


def test_unseeded_run_still_records_the_seed(world: tuple[DayStore, list[str], Path]) -> None:
    result = make(world, params=tiny(seed=None)).run()
    info = json.loads((result.out_dir / "run.json").read_text())
    assert info["seedFixed"] is False and isinstance(info["seed"], int)
    assert info["seed"] == result.seed


def test_keep_all_stages(world: tuple[DayStore, list[str], Path]) -> None:
    result = make(world, keep_all_stages=True).run()
    names = sorted(p.name for p in result.out_dir.glob("ch_*"))
    assert names == [
        "ch_0008_non-fade_model.pt",
        "ch_0016_fade_model.pt",
        "ch_0016_non-fade_model.pt",
    ]


def test_existing_run_needs_resume(world: tuple[DayStore, list[str], Path]) -> None:
    make(world).run()
    with pytest.raises(tr.TrainingError, match="--resume"):
        make(world).run()


def test_same_seed_gives_the_same_model(world: tuple[DayStore, list[str], Path]) -> None:
    a = compat.load_checkpoint(make(world, "a").run().final_model).model.state_dict()
    b = compat.load_checkpoint(make(world, "b").run().final_model).model.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


class _StopError(Exception):
    pass


def test_resume_skips_completed_stages_and_matches_an_uninterrupted_run(
    world: tuple[DayStore, list[str], Path],
) -> None:
    reference = make(world, "ref").run()

    def stop_after_first_stage(event: tr.Progress) -> None:
        if event.kind == "stage_end" and event.stage is not None and event.stage.index == 0:
            raise _StopError

    with pytest.raises(_StopError):
        make(world, "cut", progress=stop_after_first_stage).run()
    cut = world[2] / "cut"
    assert [p.name for p in cut.glob("ch_*")] == ["ch_0008_non-fade_model.pt"]
    assert json.loads((cut / "run.json").read_text())["status"] == "running"

    started: list[int] = []
    resumed = make(
        world,
        "cut",
        progress=lambda e: (
            started.append(e.stage.index) if e.kind == "stage_start" and e.stage else None
        ),
    ).run(resume=True)
    assert started == [1, 2] and resumed.resumed_from == 0  # stage 0 was not trained again
    assert [r.name for r in resumed.stages] == [r.name for r in reference.stages]
    a = compat.load_checkpoint(reference.final_model).model.state_dict()
    b = compat.load_checkpoint(resumed.final_model).model.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert resumed.stages[0].epoch_losses == reference.stages[0].epoch_losses  # history restored


def test_resume_without_seed_reuses_the_recorded_seed(
    world: tuple[DayStore, list[str], Path],
) -> None:
    def stop(event: tr.Progress) -> None:
        if event.kind == "stage_end":
            raise _StopError

    first = make(world, params=tiny(seed=None), progress=stop)
    with pytest.raises(_StopError):
        first.run()
    second = make(world, params=tiny(seed=None))
    result = second.run(resume=True)
    assert result.seed == first.seed and result.seed_fixed is False


def test_resume_refuses_other_days_or_seed(world: tuple[DayStore, list[str], Path]) -> None:
    store, days, tmp = world

    def stop(event: tr.Progress) -> None:
        if event.kind == "stage_end":
            raise _StopError

    with pytest.raises(_StopError):
        make(world, progress=stop).run()
    with pytest.raises(tr.TrainingError, match="different set of days"):
        tr.Trainer(tiny(), store, days[:3], tmp / "run").run(resume=True)
    with pytest.raises(tr.TrainingError, match="seed"):
        tr.Trainer(tiny(seed=2), store, days, tmp / "run").run(resume=True)


# ---------------------------------------------------------------------------- the quirk


def _lrs(result: tr.RunResult) -> list[list[float]]:
    return [r.lrs for r in result.stages]


def test_legacy_param_group_lr_quirk_is_kept_by_default(
    world: tuple[DayStore, list[str], Path],
) -> None:
    legacy = _lrs(make(world, "l").run())
    assert legacy == [[1e-3], [5e-4, 1e-3], [5e-4, 1e-3]]  # new group: the undecayed default
    fixed = _lrs(make(world, "d", params=tiny(legacy_param_group_lr=False)).run())
    assert fixed == [[1e-3], [5e-4, 5e-4], [5e-4, 5e-4]]


def test_scheduler_steps_once_per_resolution(world: tuple[DayStore, list[str], Path]) -> None:
    store, days, tmp = world
    p = TrainParams(
        dims=(8, 6, 4), convs=(2, 2, 1), max_resolution=32, batch_base=4, epochs_base=8,
        epochs_cap=1, seed=3,
    )  # fmt: skip
    result = tr.Trainer(p, store, days[:2], tmp / "three").run()
    assert [r.lrs[0] for r in result.stages] == [1e-3, 5e-4, 5e-4, 2.5e-4, 2.5e-4]
    assert result.stages[3].lrs == [2.5e-4, 5e-4, 1e-3]  # legacy: group 2 starts at 1e-3


# ---------------------------------------------------------------------------- guards


def test_nan_loss_stops_with_a_clear_error(
    world: tuple[DayStore, list[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tr, "weighted_bce", lambda pred, y, norm: pred.sum() * float("nan"))
    with pytest.raises(tr.NaNLossError, match="resolution 8"):
        make(world).run()


def test_unreadable_days_are_dropped_and_recorded(world: tuple[DayStore, list[str], Path]) -> None:
    store, days, tmp = world
    (store.cubes_dir / f"{days[0]}.npy").write_bytes(b"junk")  # type: ignore[operator]
    runner = tr.Trainer(tiny(), store, days, tmp / "bad")
    result = runner.run()
    info = json.loads((result.out_dir / "run.json").read_text())
    assert runner.days == sorted(days[1:])
    assert [s["date"] for s in info["days"]["skipped"]] == [days[0]]


def test_no_readable_day_is_an_error(world: tuple[DayStore, list[str], Path]) -> None:
    store, days, tmp = world
    for d in days:
        (store.cubes_dir / f"{d}.npy").write_bytes(b"junk")  # type: ignore[operator]
    with pytest.raises(tr.TrainingError, match="none of the training days"):
        tr.Trainer(tiny(), store, days, tmp / "none").run()


# ---------------------------------------------------------------------------- checkpoints


def test_checkpoint_round_trip_with_trainer_state(tmp_path: Path) -> None:
    from tests.train_helpers import tiny_model, tiny_params

    model = tiny_model(step=1)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    model.train()(torch.zeros(2, 8, 16, 16)).sum().backward()
    opt.step()
    path = compat.save_checkpoint(
        tmp_path / "c.pt", model, tiny_params(), trainer={"optimizer": opt.state_dict()}
    )
    ckpt = compat.load_checkpoint(path)
    assert ckpt.step == 1 and ckpt.trainer is not None
    sd = ckpt.model.state_dict()
    assert all(torch.equal(sd[k], v) for k, v in model.state_dict().items())
    assert ckpt.trainer["optimizer"]["param_groups"][0]["lr"] == 0.01
    assert (
        compat.load_checkpoint(
            compat.save_checkpoint(tmp_path / "d.pt", model, tiny_params())
        ).trainer
        is None
    )


def test_load_model_accepts_our_checkpoint_and_refuses_fade_ones(
    world: tuple[DayStore, list[str], Path],
) -> None:
    result = make(world, keep_all_stages=True).run()
    model, kind = compat.load_model(result.final_model)
    assert kind == "checkpoint" and not model.training
    with pytest.raises(compat.ModelFileError, match="fade-in"):
        compat.load_model(result.out_dir / "ch_0016_fade_model.pt")
    with pytest.raises(compat.ModelFileError):
        compat.load_model(result.out_dir / "run.json")
