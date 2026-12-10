import os
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from chasm.train import compat  # noqa: E402
from chasm.train import model as net  # noqa: E402
from chasm.train.params import TrainParams  # noqa: E402
from tests.train_helpers import (  # noqa: E402
    OLD_MODULE,
    random_cube,
    tiny_model,
    tiny_params,
    write_old_style_model,
)


def _forward(model: net.CHRONNOS, size: int = 32) -> Any:
    x = torch.from_numpy(random_cube(size, 8)).unsqueeze(0)
    with torch.no_grad():
        return model.eval()(x)


def test_synthetic_old_style_model_loads_and_computes_the_same(tmp_path: Path) -> None:
    model = tiny_model()
    path = write_old_style_model(tmp_path / "old.pt", model)
    with zipfile.ZipFile(path) as zf:  # really the old layout
        assert OLD_MODULE.encode() in zf.read(next(n for n in zf.namelist() if n.endswith(".pkl")))
    loaded = compat.load_published_model(path)
    assert isinstance(loaded, net.CHRONNOS)
    assert not loaded.training
    assert torch.equal(_forward(loaded), _forward(model))
    assert {k: v.shape for k, v in loaded.state_dict().items()} == {
        k: v.shape for k, v in model.state_dict().items()
    }


def test_the_public_chronnos_package_path_is_mapped_too(tmp_path: Path) -> None:
    path = write_old_style_model(tmp_path / "old.pt", tiny_model())
    # same archive, with the module path of the public chronnos package
    old, new = OLD_MODULE.encode(), b"chronnos.train.model"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp_path / "pub.pt", "w") as zout:
        for info in zin.infolist():
            body = zin.read(info.filename)
            if info.filename.endswith("data.pkl"):
                # lengths differ: pickle string opcodes carry a length, so rewrite via replace
                # only when it is safe (the GLOBAL opcode is newline terminated)
                body = body.replace(old, new)
            zout.writestr(info, body)
    assert isinstance(compat.load_published_model(tmp_path / "pub.pt"), net.CHRONNOS)


class _Gadget:
    """Pickles as a call to an arbitrary function, like a malicious model file."""

    def __init__(self, fn: Any, *args: Any) -> None:
        self.fn, self.args = fn, args

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return self.fn, self.args


def _gadgets(marker: Path) -> list[Any]:
    code = f"open({str(marker)!r}, 'w').write('x')"
    return [
        _Gadget(os.system, f'python -c "{code}"'),
        _Gadget(subprocess.call, ["python", "-c", code]),
        _Gadget(subprocess.Popen, ["python", "-c", code]),
        _Gadget(eval, code),
        _Gadget(exec, code),
        _Gadget(getattr, "x", "upper"),
        _Gadget(open, str(marker), "w"),
    ]


def test_allowlist_rejects_gadgets_and_runs_nothing(tmp_path: Path) -> None:
    marker = tmp_path / "pwned"
    for i, gadget in enumerate(_gadgets(marker)):
        path = tmp_path / f"evil{i}.pt"
        torch.save(gadget, path)
        with pytest.raises(compat.UnsafeModelError, match="blocked global"):
            compat.load_published_model(path)
        assert not marker.exists()


def test_a_gadget_hidden_inside_a_valid_looking_model_is_rejected(tmp_path: Path) -> None:
    marker = tmp_path / "pwned"
    model = tiny_model()
    model.evil = _Gadget(eval, f"open({str(marker)!r}, 'w')")  # type: ignore[assignment]
    path = write_old_style_model(tmp_path / "wrapped.pt", model)
    with pytest.raises(compat.UnsafeModelError):
        compat.load_published_model(path)
    assert not marker.exists()


def test_other_torch_and_numpy_globals_are_not_on_the_allowlist(tmp_path: Path) -> None:
    for obj in (_Gadget(torch.nn.Linear, 2, 2), _Gadget(torch.zeros, 2)):
        torch.save(obj, tmp_path / "x.pt")
        with pytest.raises(compat.UnsafeModelError):
            compat.load_published_model(tmp_path / "x.pt")


def test_a_pickle_of_the_wrong_kind_is_not_accepted(tmp_path: Path) -> None:
    torch.save({"a": 1}, tmp_path / "dict.pt")
    with pytest.raises(compat.ModelFileError, match="expected a CHRONNOS"):
        compat.load_published_model(tmp_path / "dict.pt")


def test_missing_and_non_archive_files_are_model_file_errors(tmp_path: Path) -> None:
    with pytest.raises(compat.ModelFileError, match="not found"):
        compat.load_published_model(tmp_path / "nope.pt")
    (tmp_path / "junk.pt").write_bytes(b"not a zip")
    with pytest.raises(compat.ModelFileError, match="zip"):
        compat.load_published_model(tmp_path / "junk.pt")


def test_checkpoint_round_trip_restores_architecture_and_weights(tmp_path: Path) -> None:
    params = tiny_params()
    for step, fade in ((0, False), (1, True), (2, False)):
        model = net.CHRONNOS.at_stage(params, step, fade)
        path = compat.save_checkpoint(tmp_path / f"c{step}.pt", model, params, extra={"epoch": 4})
        ck = compat.load_checkpoint(path)
        assert (ck.step, ck.fade, ck.params, ck.extra) == (step, fade, params, {"epoch": 4})
        assert ck.model.step == step and ck.model.fade == fade
        for key, value in model.state_dict().items():
            assert torch.equal(value, ck.model.state_dict()[key])
    assert not list(tmp_path.glob("*.part"))


def test_checkpoint_loads_with_weights_only(tmp_path: Path) -> None:
    params = tiny_params()
    path = compat.save_checkpoint(tmp_path / "c.pt", net.CHRONNOS.from_params(params), params)
    data = torch.load(path, weights_only=True)  # would raise on any arbitrary object
    assert data["format"] == compat.CHECKPOINT_FORMAT


def test_checkpoint_loader_refuses_a_published_style_file(tmp_path: Path) -> None:
    path = write_old_style_model(tmp_path / "old.pt", tiny_model())
    with pytest.raises(compat.ModelFileError):
        compat.load_checkpoint(path)  # weights_only=True cannot unpickle a module
    with pytest.raises(compat.ModelFileError, match="not found"):
        compat.load_checkpoint(tmp_path / "nope.pt")


def test_checkpoint_of_another_format_is_refused(tmp_path: Path) -> None:
    torch.save({"format": "something-else", "version": 1}, tmp_path / "x.pt")
    with pytest.raises(compat.ModelFileError, match="not a"):
        compat.load_checkpoint(tmp_path / "x.pt")


SAMPLE = os.environ.get("CHASM_SAMPLE_DIR")


@pytest.mark.skipif(not SAMPLE, reason="set CHASM_SAMPLE_DIR to the Zenodo data folder")
@pytest.mark.parametrize("name", ["971", "1112", "1407"])
def test_real_published_model_maps_one_to_one(name: str) -> None:
    path = Path(str(SAMPLE)) / "chasm_swpc_models" / f"CHASM_SWPC_{name}_model.pt"
    if not path.is_file():
        pytest.skip(f"{path} not present")
    model = compat.load_published_model(path)
    ours = net.CHRONNOS.at_stage(TrainParams(), 6, False)
    assert {k: tuple(v.shape) for k, v in model.state_dict().items()} == {
        k: tuple(v.shape) for k, v in ours.state_dict().items()
    }
    ours.load_state_dict(model.state_dict())  # strict: every key and shape
    assert (model.step, model.fade) == (6, False)
