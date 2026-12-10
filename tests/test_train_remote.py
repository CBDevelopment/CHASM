"""The lean pod entry point `python -m chasm.train.remote`: what it imports, what it needs, what it
writes, and that a restarted container never retrains a finished run. CPU only, tiny model."""

import ast
import json
import re
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from chasm.compute import remote_train
from chasm.train import remote as remote_mod
from chasm.train.params import TrainParams
from tests.test_remote_entry import FORBIDDEN, ROOT, _module_file, closure
from tests.train_data import DAYS, write_dates, write_fits_day, write_mask

ENTRY = "chasm.train.remote"
# torch comes from the pod image; numpy and astropy from the `remote-train` extra.
LEAN_IMPORTS = {"numpy", "astropy", "torch"}


def test_entry_closure_uses_only_the_lean_packages() -> None:
    modules, third = closure(ENTRY)
    assert {"chasm.train.remote", "chasm.train.trainer", "chasm.data.sdo"} <= modules
    assert third <= LEAN_IMPORTS, f"not in the lean set: {sorted(third - LEAN_IMPORTS)}"
    assert not (third | {m.split(".")[1] for m in modules if m.count(".")}) & FORBIDDEN


def test_entry_closure_never_reaches_the_cli_layer() -> None:
    modules, _ = closure(ENTRY)
    banned = (
        "chasm.cli",
        "chasm.commands",
        "chasm.ui",
        "chasm.compute",
        "chasm.gui",
        "chasm.setup",
        "chasm.sam",
    )
    assert sorted(m for m in modules if m.startswith(banned)) == []


def test_importing_the_entry_loads_no_cli_libraries() -> None:
    code = (
        "import sys, chasm.train.remote;"
        "bad = sorted(m for m in ('typer','rich','httpx','click','questionary','chasm.cli',"
        "'chasm.ui','chasm.commands','torch') if m in sys.modules); print(bad)"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"  # torch is imported only when training starts


def test_entry_closure_is_python_312_syntax() -> None:
    modules, _ = closure(ENTRY)
    for name in sorted(modules):
        file = _module_file(name)
        assert file is not None
        ast.parse(file.read_text(encoding="utf-8"), filename=str(file), feature_version=(3, 12))


def test_entry_does_not_print() -> None:
    tree = ast.parse(Path(remote_mod.__file__).read_text(encoding="utf-8"))
    assert "print" not in {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }


def test_lean_requirements_match_the_remote_train_extra() -> None:
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]

    def dist(req: str) -> str:
        return re.split(r"[<>=!~\[ ;]", req, maxsplit=1)[0].lower()

    assert {dist(r) for r in extras["remote-train"]} == set(remote_train.LEAN_REQUIREMENTS)
    assert FORBIDDEN.isdisjoint(dist(r) for r in extras["remote-train"])


# ---- the command line the client builds is the one the pod parses ------------------------


def make_plan(tmp_path: Path, **kw: Any) -> remote_train.TrainPlan:
    root = tmp_path / "data"
    for day in DAYS:
        write_mask(root, day)
        write_fits_day(root, day)
    for name in ("971", "1112", "1407"):
        write_dates(root, name, DAYS)
    return remote_train.plan_training_upload(root, "1112", **kw)


def test_parser_accepts_every_flag_the_client_builds(tmp_path: Path) -> None:
    plan = make_plan(tmp_path, limit=2)
    job = "20261209-0142-train-a1b2c3"
    cmd = remote_train.pod_command(plan, job, max_resolution=64, seed=7, legacy_lr=False)
    assert cmd[:3] == ("python3", "-m", ENTRY)
    args = remote_mod.build_parser().parse_args(cmd[3:])
    assert args.job_id == job and args.dataset == "1112" and args.max_resolution == 64
    assert args.seed == 7 and args.limit == 2 and args.decayed_param_group_lr is True
    assert str(args.run_dir).replace("\\", "/") == f"/workspace/runs/{job}"
    assert str(args.out).replace("\\", "/") == f"/workspace/jobs/{job}/outputs"
    overlay = replace(plan, extra_overlay=True)
    cmd = remote_train.pod_command(overlay, job)
    assert remote_mod.build_parser().parse_args(cmd[3:]).extra_aia_dir == [
        Path("/workspace/data_extra")
    ]


# ---- a real (tiny) run -------------------------------------------------------------------


def tiny_params() -> TrainParams:
    return TrainParams(
        dims=(8, 6),
        convs=(2, 2),
        max_resolution=16,
        batch_base=4,
        epochs_base=16,
        epochs_cap=1,
    )


class StubParams:
    """Stands in for TrainParams so the entry builds the tiny network (the real one is 67 M)."""

    def truncated(self, max_resolution: int) -> TrainParams:
        assert max_resolution == 16
        return tiny_params()


@pytest.fixture
def pod(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    pytest.importorskip("torch")
    monkeypatch.setattr(remote_mod, "TrainParams", StubParams)
    data = tmp_path / "data"
    days = DAYS[:4]  # Jan-Apr
    for i, day in enumerate(days):
        write_mask(data, day, i)
        write_fits_day(data, day)
    days_file = tmp_path / "days.txt"
    days_file.write_text("\n".join(days) + "\n", encoding="utf-8")
    run_dir, out = tmp_path / "runs" / "J", tmp_path / "jobs" / "J" / "outputs"
    argv = [
        "--data-dir", str(data), "--days-file", str(days_file), "--dataset", "1112",
        "--job-id", "J", "--run-dir", str(run_dir), "--out", str(out),
        "--max-resolution", "16", "--seed", "3",
    ]  # fmt: skip
    return {"argv": argv, "run_dir": run_dir, "out": out, "days": days}


def test_run_trains_hands_back_the_model_and_cleans_up(
    pod: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert remote_mod.run(pod["argv"]) == 0
    out, run_dir = pod["out"], pod["run_dir"]
    assert sorted(p.name for p in out.iterdir()) == [
        "done.json",
        "final_model.pt",
        "history.json",
        "run.json",
    ]
    done = json.loads((out / "done.json").read_text())
    final = out / "final_model.pt"
    assert done["jobId"] == "J" and done["finalModel"]["bytes"] == final.stat().st_size
    assert done["finalModel"]["sha256"] == remote_mod.sha256_file(final)
    run = json.loads((out / "run.json").read_text())
    assert run["status"] == "completed" and run["seed"] == 3 and run["seedFixed"] is True
    assert sorted(run["days"]["used"]) == pod["days"]
    assert len(json.loads((out / "history.json").read_text())) == run["totalStages"] == 3
    # the stage checkpoint is gone, only the done marker (and run.json) stay in the run folder
    assert not list(run_dir.glob("ch_*_model.pt")) and (run_dir / "done.json").is_file()
    assert not list(out.glob("*.part")) and not (run_dir / "final_model.pt").exists()
    printed = capsys.readouterr().out
    assert "stage 0 8px fixed" in printed and "finished in" in printed


def test_a_restarted_container_does_not_retrain_a_finished_run(
    pod: dict[str, Any], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert remote_mod.run(pod["argv"]) == 0
    model = pod["out"] / "final_model.pt"
    before = (model.read_bytes(), (pod["out"] / "done.json").read_bytes())
    capsys.readouterr()

    def boom(*a: object, **k: object) -> int:
        raise AssertionError("trained again")

    monkeypatch.setattr(remote_mod, "train", boom)
    assert remote_mod.run(pod["argv"]) == 0
    assert "already finished" in capsys.readouterr().out
    assert (model.read_bytes(), (pod["out"] / "done.json").read_bytes()) == before


def test_a_run_interrupted_after_a_stage_resumes_instead_of_restarting(
    pod: dict[str, Any], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chasm.train import trainer as trainer_mod

    real = trainer_mod.Trainer._train_stage
    calls: list[int] = []

    def stop_after_first(self: Any, st: Any, stage: Any, days: Any) -> Any:
        calls.append(stage.index)
        if len(calls) == 2:  # the container dies while training stage 1
            raise KeyboardInterrupt
        return real(self, st, stage, days)

    monkeypatch.setattr(trainer_mod.Trainer, "_train_stage", stop_after_first)
    with pytest.raises(KeyboardInterrupt):
        remote_mod.run(pod["argv"])
    assert [p.name for p in pod["run_dir"].glob("ch_*_model.pt")] == ["ch_0008_non-fade_model.pt"]
    assert not (pod["out"] / "final_model.pt").exists()
    monkeypatch.setattr(trainer_mod.Trainer, "_train_stage", real)
    capsys.readouterr()
    assert remote_mod.run(pod["argv"]) == 0  # the restarted container
    printed = capsys.readouterr().out
    assert "resuming" in printed and "stage 0 8px" not in printed
    assert (pod["out"] / "final_model.pt").is_file()


def test_a_crash_between_training_and_hand_over_only_finishes_the_hand_over(
    pod: dict[str, Any], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_finalize = remote_mod.finalize
    monkeypatch.setattr(remote_mod, "finalize", lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
    assert remote_mod.run(pod["argv"]) == 1  # trained, hand-over failed
    assert (pod["run_dir"] / "final_model.pt").is_file()
    monkeypatch.setattr(remote_mod, "finalize", real_finalize)
    monkeypatch.setattr(
        remote_mod, "train", lambda *a, **k: (_ for _ in ()).throw(AssertionError("retrained"))
    )
    capsys.readouterr()
    assert remote_mod.run(pod["argv"]) == 0
    assert "finishing the hand-over" in capsys.readouterr().out
    assert (pod["out"] / "final_model.pt").is_file()


def test_missing_days_file_and_empty_days_are_clean_errors(
    pod: dict[str, Any], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    argv = list(pod["argv"])
    argv[argv.index("--days-file") + 1] = str(tmp_path / "nope.txt")
    assert remote_mod.run(argv) == 1 and "error:" in capsys.readouterr().out
    empty = tmp_path / "empty.txt"
    empty.write_text("\n")
    argv[argv.index("--days-file") + 1] = str(empty)
    assert remote_mod.run(argv) == 1 and "lists no days" in capsys.readouterr().out
