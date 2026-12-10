import ast
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from chasm.train.params import TrainParams

SRC = Path(__file__).resolve().parents[1] / "src" / "chasm" / "train"


def test_resolutions_are_the_paper_stages() -> None:
    assert TrainParams().resolutions == [8, 16, 32, 64, 128, 256, 512]


def test_schedule_matches_paper_table_13() -> None:
    p = TrainParams()
    assert [p.batch_size(r) for r in p.resolutions] == [64, 32, 16, 8, 4, 2, 1]
    assert [p.epochs(r) for r in p.resolutions] == [100, 100, 100, 80, 40, 20, 10]


def test_defaults_are_the_published_configuration() -> None:
    p = TrainParams()
    assert p.dims == (1024, 512, 256, 128, 64, 32, 16)
    assert p.convs == (3, 3, 3, 2, 2, 2, 1)
    assert (p.lr, p.betas, p.weight_decay, p.gamma) == (1e-3, (0.0, 0.99), 1e-8, 0.5)
    assert (p.dropout, p.channels, p.flip_prob, p.seed) == (0.2, 8, 0.5, None)


def test_frozen() -> None:
    with pytest.raises(FrozenInstanceError):
        TrainParams().lr = 1.0  # type: ignore[misc]


def test_json_round_trip() -> None:
    p = TrainParams(dims=(8, 4), convs=(2, 2), max_resolution=16, seed=3)
    assert TrainParams.from_json(p.to_json()) == p


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dims": (8, 4), "convs": (2,)},
        {"dims": (), "convs": ()},
        {"start_resolution": 0},
        {"max_resolution": 256},  # 7 stages from 8 reach 512
    ],
)
def test_inconsistent_configuration_is_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        TrainParams(**kwargs)  # type: ignore[arg-type]


def _imports(name: str) -> set[str]:
    tree = ast.parse((SRC / name).read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module.split(".")[0])
    return found


@pytest.mark.parametrize(
    "name",
    [
        "params.py",
        "metrics.py",
        "model.py",
        "compat.py",
        "dataset.py",
        "trainer.py",
        "days.py",
        "remote.py",
    ],
)
def test_pod_modules_parse_as_python_312(name: str) -> None:
    ast.parse((SRC / name).read_text(encoding="utf-8"), feature_version=(3, 12))


@pytest.mark.parametrize("path", sorted(SRC.glob("*.py")), ids=lambda p: p.name)
def test_train_package_has_no_cli_dependencies(path: Path) -> None:
    assert not {"typer", "rich"} & _imports(path.name)
    assert "print" not in {
        n.func.id
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }


@pytest.mark.parametrize("name", ["params.py", "metrics.py", "evaluate.py", "days.py"])
def test_light_modules_do_not_import_torch(name: str) -> None:
    assert "torch" not in _imports(name)
