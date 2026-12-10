"""Nothing is written into the Zenodo download folder; only `zenodo download` may do that.

The guard is `chasm.data.guard.ensure_outside_data`; every writing command calls it through
`chasm.ui.guard_output` and answers a path inside the data folder with exit 2.
"""

import ast
import os
import re
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chasm.cli import app
from chasm.data.guard import WriteIntoDataError, ensure_outside_data, is_inside
from tests import eval_dataset
from tests.train_helpers import tiny_model, write_old_style_model

runner = CliRunner()
COMMANDS = Path(__file__).resolve().parents[1] / "src" / "chasm" / "commands"


def _files(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))


# --- the guard itself -------------------------------------------------------------------------


def test_guard_accepts_a_sibling_and_rejects_the_folder_and_what_is_below(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    ensure_outside_data(tmp_path / "processed_data" / "x", data)
    ensure_outside_data(tmp_path / "data2", data)  # a name prefix is not "inside"
    for bad in (data, data / "sdo", data / "a" / "b" / "c.npy", data / "a" / ".." / "b"):
        with pytest.raises(WriteIntoDataError) as info:
            ensure_outside_data(bad, data)
        assert info.value.data_dir == data


def test_guard_checks_dot_data_of_the_working_folder_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(WriteIntoDataError):
        ensure_outside_data(Path("data") / "new" / "file.txt")
    ensure_outside_data(Path("processed_data") / "file.txt")


def test_guard_follows_dotdot_and_links(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    assert is_inside(tmp_path / "other" / ".." / "data" / "x", data)
    link = tmp_path / "link"
    try:
        link.symlink_to(data, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    assert is_inside(link / "new", data)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows paths ignore case")
def test_guard_ignores_case_on_windows(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    assert is_inside(Path(str(tmp_path).upper()) / "DATA" / "x", data)
    assert os.path.normcase("A") == "a"


def test_a_path_that_does_not_exist_yet_is_judged_by_where_it_would_be(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    assert is_inside(data / "not" / "yet" / "there", data)
    assert not is_inside(tmp_path / "not" / "yet" / "there", data)


# --- every writing command refuses an output inside the data folder --------------------------


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """tmp/data (empty, the 'download'), tmp/in/* (inputs elsewhere), cwd = tmp."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    for name in ("drawings", "selections", "extra"):
        (tmp_path / "in" / name).mkdir(parents=True)
    write_old_style_model(tmp_path / "in" / "model.pt", tiny_model())
    return tmp_path


def _case(name: str, args: list[str]) -> tuple[str, list[str]]:
    return name, args


def _cases() -> list[tuple[str, list[str]]]:
    d = "data"
    m = "in/model.pt"
    return [
        _case("predict", ["train", "predict", "-m", m, "-d", d, "-o", f"{d}/preds"]),
        _case("predict-default-data", ["train", "predict", "-m", m, "-o", f"{d}/preds"]),
        _case("run-out", ["train", "run", "-d", d, "--out", f"{d}/run", "--dry-run"]),
        _case(
            "run-cubes",
            ["train", "run", "-d", d, "--out", "processed_data/r", "--cubes-dir", f"{d}/cubes"],
        ),
        _case("eval-csv", ["train", "eval", "-m", m, "-d", d, "--per-image-csv", f"{d}/x.csv"]),
        _case("eval-latex", ["train", "eval", "-m", m, "-d", d, "--latex", f"{d}/x.tex"]),
        _case("import", ["train", "import", "20261209-0142-train-a1b2c3", "--out", f"{d}/imp"]),
        _case(
            "prep-masks",
            ["prep", "masks", "in/drawings", "-s", "in/selections", "-d", d, "-o", f"{d}/masks"],
        ),
        _case("prep-sdo", ["prep", "sdo", d, "--out", f"{d}/cubes"]),
        _case("prep-sdo-raw", ["prep", "sdo", d, "--raw", "--out", f"{d}/aia_fixed"]),
        _case("prep-dates", ["prep", "dates", "-d", d, "--out", f"{d}/dates"]),
        _case("sdo-download", ["sdo", "download", "--out", f"{d}/sdo", "--dry-run"]),
        _case("swpc-download", ["swpc", "download", "--year", "2017", "--out", f"{d}/dr", "-n"]),
        _case("sam-process", ["sam", "process-swpc", "in/drawings", "-o", f"{d}/masks"]),
        _case("sam-import", ["sam", "import", "job1", "--dest", f"{d}/masks"]),
        _case("gui", ["gui", "--data-dir", d, "--save-dir", f"{d}/saved", "--no-browser"]),
        _case("job-download", ["job", "download", "job1", "-o", f"{d}/jobs"]),
    ]


@pytest.mark.parametrize(("name", "args"), _cases(), ids=[c[0] for c in _cases()])
def test_every_writing_command_refuses_an_output_inside_the_data_folder(
    world: Path, name: str, args: list[str]
) -> None:
    before = _files(world / "data")
    result = runner.invoke(app, args)
    assert result.exit_code == 2, (name, result.stdout, result.stderr)
    assert "data folder" in result.stderr and "processed_data/" in result.stderr
    assert _files(world / "data") == before == []


def test_an_output_next_to_the_data_folder_is_not_refused(world: Path) -> None:
    args = ["prep", "dates", "-d", "data", "--out", "processed_data/dates", "--dry-run"]
    result = runner.invoke(app, args)
    assert "data folder" not in result.stderr  # fails later (no selections), never on the guard


def test_the_data_dir_option_is_guarded_not_only_the_default(world: Path) -> None:
    elsewhere = world / "zenodo_copy"
    elsewhere.mkdir()
    result = runner.invoke(
        app, ["prep", "dates", "-d", str(elsewhere), "--out", str(elsewhere / "dates")]
    )
    assert result.exit_code == 2 and "data folder" in result.stderr
    assert _files(elsewhere) == []


def test_the_data_dir_env_var_is_guarded_too(world: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    elsewhere = world / "zenodo_copy"
    elsewhere.mkdir()
    monkeypatch.setenv("CHASM_TRAIN_DATA_DIR", str(elsewhere))
    result = runner.invoke(app, ["sdo", "download", "--out", str(elsewhere / "sdo"), "-n"])
    assert result.exit_code == 2 and "data folder" in result.stderr


# --- the real default of `train predict` lands under processed_data/predictions/<stem> --------


def test_train_predict_without_out_writes_to_processed_data_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    eval_dataset.build(tmp_path / "data")
    snapshot = _files(tmp_path / "data")
    (tmp_path / "models").mkdir()
    model = write_old_style_model(tmp_path / "models" / "CHASM_SWPC_1112_model.pt", tiny_model())
    result = runner.invoke(app, ["train", "predict", "-m", str(model), "--device", "cpu"])
    assert result.exit_code == 0, result.stderr
    out = tmp_path / "processed_data" / "predictions" / "CHASM_SWPC_1112_model"
    assert sorted(p.name for p in out.glob("*.npy")) == [f"{d}.npy" for d in eval_dataset.TEST]
    assert _files(tmp_path / "data") == snapshot  # nothing new in the download folder


# --- no command defaults an OUTPUT option into data/ ------------------------------------------

OUTPUT_PARAMS = re.compile(
    r"^(out|out_dir|dest|save_dir|per_image_csv|latex|cubes_dir|output|keep_full_dir)$"
)
# (file, parameter) -> why a default starting with "data" is allowed: it is only ever read,
# except zenodo download, the one command that writes the download.
ALLOWED_DATA_DEFAULTS = {
    ("gui.py", "DEFAULT_DATA"): "input: the download the GUI reads",
    ("prep.py", "drawings_dir"): "input",
    ("prep.py", "selections"): "input",
    ("prep.py", "src_dir"): "input",
    ("prep.py", "_DATA_DIR_DEFAULT"): "input (--data-dir)",
    ("prep_dates.py", "data_dir"): "input (--data-dir)",
    ("runpod_wizard.py", "drawings"): "input: drawings to upload",
    ("sam.py", "input_dir"): "input: drawings",
    ("sam.py", "drawings"): "input: drawings",
    ("sdo.py", "drawings"): "input: drawings give the request times",
    ("train.py", "data_dir"): "input (--data-dir)",
    ("train_predict.py", "data_dir"): "input (--data-dir)",
    ("zenodo.py", "out"): "the one command allowed to write into data/",
    ("hf.py", "out_dir"): "the other: the Hugging Face copy of the same download",
}


def _data_defaults() -> list[tuple[str, str, str]]:
    found: list[tuple[str, str, str]] = []

    def path_value(node: ast.expr | None) -> str | None:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "Path"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value.startswith("data")
        ):
            return node.args[0].value
        return None

    for path in sorted(COMMANDS.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                args = node.args
                positional = [*args.posonlyargs, *args.args]
                pairs = list(
                    zip(
                        positional[len(positional) - len(args.defaults) :],
                        args.defaults,
                        strict=True,
                    )
                )
                pairs += [
                    (a, d) for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True) if d
                ]
                for arg, default in pairs:
                    if (value := path_value(default)) is not None:
                        found.append((path.name, arg.arg, value))
            elif isinstance(node, ast.Assign | ast.AnnAssign) and isinstance(
                getattr(node, "value", None), ast.Call
            ):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and (value := path_value(node.value)):
                        found.append((path.name, target.id, value))
    return found


def test_no_output_option_defaults_into_the_data_folder() -> None:
    defaults = _data_defaults()
    assert defaults, "the scan found nothing: it is broken"
    for file, param, value in defaults:
        assert (file, param) in ALLOWED_DATA_DEFAULTS, (
            f"{file}: {param} defaults to {value!r}; only listed inputs may default into data/ "
            "(outputs go to processed_data/)"
        )
        if (file, param) not in {("zenodo.py", "out"), ("hf.py", "out_dir")}:
            assert not OUTPUT_PARAMS.match(param), f"{file}: output option {param} -> {value!r}"
    for key in ALLOWED_DATA_DEFAULTS:
        assert any((f, p) == key for f, p, _ in defaults), f"stale allowlist entry {key}"


def test_the_only_commands_that_write_into_data_are_the_two_downloads() -> None:
    writers = [
        p.name for p in COMMANDS.glob("*.py") if "guard_output(" in p.read_text(encoding="utf-8")
    ]
    assert "zenodo.py" not in writers
    assert "hf.py" not in writers
    assert {"train.py", "train_predict.py", "train_remote.py", "prep.py", "prep_dates.py"} <= set(
        writers
    )
    assert {"sdo.py", "swpc.py", "sam.py", "gui.py", "job.py"} <= set(writers)
