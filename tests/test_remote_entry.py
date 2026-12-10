"""The lean pod entry point (`python -m chasm.sam.remote`): what it imports, what it needs, what it
writes. Nothing here touches the network or a GPU."""

import ast
import io
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from chasm.compute import remote_sam
from chasm.data import names
from chasm.data.npz import load_npz
from chasm.sam import fetch
from chasm.sam import remote as remote_mod
from chasm.sam.checkpoints import SamError

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ENTRY = "chasm.sam.remote"
# Third-party modules the pod may import: the lean extra, plus torch/torchvision, which come
# from the pod image (segment_anything needs them).
LEAN_IMPORTS = {"numpy", "PIL", "cv2", "segment_anything", "torch", "torchvision"}
# httpx is imported inside the functions of `checkpoints` that talk HTTP (the CLI's download
# path). The entry never calls them (it uses `fetch`); test_importing_the_entry_loads_no_cli_
# libraries proves httpx is not loaded.
LAZY_EXEMPT = {("chasm.sam.checkpoints", "httpx")}
FORBIDDEN = {"typer", "rich", "httpx", "click", "requests", "questionary", "pandas", "matplotlib"}


def _module_file(name: str) -> Path | None:
    base = SRC.joinpath(*name.split("."))
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    return None


def _type_checking_nodes(tree: ast.AST) -> set[int]:
    """ids of every node inside an `if TYPE_CHECKING:` block (never executed)."""
    skip: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            skip.update(id(n) for stmt in node.body for n in ast.walk(stmt))
    return skip


def _imports(path: Path) -> Iterator[tuple[str, bool]]:
    """(dotted name, is_chasm_submodule_candidate) for every import in the file, nested too."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = _type_checking_nodes(tree)
    for node in ast.walk(tree):
        if id(node) in skip:
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, False
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module, False
            for alias in node.names:  # `from chasm.sam import model` imports a module
                yield f"{node.module}.{alias.name}", True


def closure(entry: str) -> tuple[set[str], set[str]]:
    """(chasm modules reached from `entry`, third-party top-level names they import)."""
    seen: set[str] = set()
    third: set[str] = set()
    todo = [entry]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        file = _module_file(name)
        if file is None:
            continue
        seen.add(name)
        parts = name.split(".")
        todo += [".".join(parts[:i]) for i in range(1, len(parts))]  # parent packages run too
        for dotted, _ in _imports(file):
            top = dotted.split(".")[0]
            if top == "chasm":
                todo.append(dotted)
            elif top not in sys.stdlib_module_names and (name, top) not in LAZY_EXEMPT:
                third.add(top)
    return seen, third


def test_entry_closure_uses_only_the_lean_packages() -> None:
    modules, third = closure(ENTRY)
    assert {"chasm.sam.remote", "chasm.sam.segment", "chasm.sam.model", "chasm.data.npz"} <= modules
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
    )
    bad = sorted(m for m in modules if m.startswith(banned))
    assert bad == []


def test_importing_the_entry_loads_no_cli_libraries() -> None:
    code = (
        "import sys, chasm.sam.remote;"
        "bad = sorted(m for m in ('typer','rich','httpx','click','questionary','chasm.cli',"
        "'chasm.ui','chasm.commands') if m in sys.modules); print(bad)"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_entry_closure_is_python_312_syntax() -> None:
    modules, _ = closure(ENTRY)
    for name in sorted(modules):
        file = _module_file(name)
        assert file is not None
        ast.parse(file.read_text(encoding="utf-8"), filename=str(file), feature_version=(3, 12))


def test_lean_requirements_match_the_remote_sam_extra() -> None:
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]

    def dist(req: str) -> str:
        return re.split(r"[<>=!~\[ ;]", req, maxsplit=1)[0].lower()

    assert {dist(r) for r in extras["remote-sam"]} == set(remote_sam.LEAN_REQUIREMENTS)
    assert FORBIDDEN.isdisjoint(dist(r) for r in extras["remote-sam"])


# ---- the checkpoint download -------------------------------------------------------------


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200, size: int | None = None) -> None:
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body) if size is None else size)}

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


BODY = b"x" * (3 * 1024 * 1024)


def fake_server(
    monkeypatch: pytest.MonkeyPatch, body: bytes = BODY
) -> list[tuple[str, dict[str, str]]]:
    calls: list[tuple[str, dict[str, str]]] = []

    def opener(url: str, headers: dict[str, str] | None = None, method: str = "GET") -> Any:
        calls.append((method, headers or {}))
        if method == "HEAD":
            return FakeResponse(b"", size=len(body))
        start = int((headers or {}).get("Range", "bytes=0-")[6:-1])
        return FakeResponse(body[start:], status=206 if start else 200)

    monkeypatch.setattr(fetch, "_open", opener)
    return calls


def test_download_writes_the_file_logs_progress_and_checks_the_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_server(monkeypatch)
    lines: list[str] = []
    path = fetch.download_checkpoint("vit_b", tmp_path / "ck", lines.append)
    assert path.name == "sam_vit_b_01ec64.pth" and path.read_bytes() == BODY
    assert not path.with_name(path.name + ".part").exists()
    assert any("100%" in line for line in lines) and any("33%" in line for line in lines)
    # the name's suffix is not a SHA-256 prefix, so there is no hash check and no warning
    assert not any("sha256" in line.lower() for line in lines)


def test_download_skips_a_complete_file_and_resumes_a_partial_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = fake_server(monkeypatch)
    ck = tmp_path / "ck"
    ck.mkdir()
    (ck / "sam_vit_b_01ec64.pth").write_bytes(BODY)
    lines: list[str] = []
    fetch.download_checkpoint("vit_b", ck, lines.append)
    assert [m for m, _ in calls] == ["HEAD"] and "already present" in lines[0]
    (ck / "sam_vit_b_01ec64.pth").unlink()
    (ck / "sam_vit_b_01ec64.pth.part").write_bytes(BODY[:1000])
    path = fetch.download_checkpoint("vit_b", ck, lines.append)
    assert calls[-1][1] == {"Range": "bytes=1000-"} and path.read_bytes() == BODY


def test_download_rejects_a_short_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def opener(url: str, headers: dict[str, str] | None = None, method: str = "GET") -> Any:
        if method == "HEAD":
            return FakeResponse(b"", size=len(BODY))
        return FakeResponse(BODY[:100])

    monkeypatch.setattr(fetch, "_open", opener)
    with pytest.raises(SamError, match="Incomplete download"):
        fetch.download_checkpoint("vit_b", tmp_path, lambda _: None)
    assert not (tmp_path / "sam_vit_b_01ec64.pth").exists()


def test_unknown_model_is_a_sam_error(tmp_path: Path) -> None:
    with pytest.raises(SamError, match="Unknown checkpoint"):
        fetch.download_checkpoint("vit_x", tmp_path, lambda _: None)


# ---- the run -----------------------------------------------------------------------------


def make_drawings(root: Path) -> None:
    for year, name in (("2017", "a.png"), ("2017", "b.png"), ("2018", "c.png")):
        (root / year).mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(root / year / name)


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No torch, no download: a fake model module and a fake mask generator."""
    import chasm.sam as sam_pkg
    from chasm.sam import segment

    class StubModel:
        @staticmethod
        def resolve_device(spec: str | None = None) -> str:
            return "cpu"

        @staticmethod
        def build_mask_generator(*a: Any, **k: Any) -> object:
            return object()

        @staticmethod
        def release(device: str) -> None:
            return None

    monkeypatch.setitem(sys.modules, "chasm.sam.model", StubModel)
    monkeypatch.setattr(sam_pkg, "model", StubModel, raising=False)  # `from chasm.sam import model`
    monkeypatch.setattr(
        segment,
        "generate_masks_for_image",
        lambda gen, image: [{"segmentation": np.ones((2, 2), bool), "area": 4}],
    )
    ck = tmp_path / "ck" / "sam_vit_b_01ec64.pth"
    ck.parent.mkdir()
    ck.write_bytes(b"x")
    monkeypatch.setattr(fetch, "download_checkpoint", lambda mt, d, say: ck)


def test_run_writes_the_same_files_as_process_swpc_and_logs_progress(
    stubbed: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, out = tmp_path / "drawings", tmp_path / "out"
    make_drawings(root)
    code = remote_mod.run(
        ["--drawings", str(root), "--year", "2017", "--out", str(out),
         "--checkpoint-dir", str(tmp_path / "ck"), "--model-type", "vit_b"]
    )  # fmt: skip
    assert code == 0
    for image in ("a.png", "b.png"):
        dest = names.sam_output_path(root / "2017" / image, root, out)
        assert dest == out / "2017" / f"{image[0]}-SAM_masks.npz" and dest.is_file()
        assert len(list(load_npz(dest).values())) == 1
    assert not (out / "2018").exists() and not list(out.rglob("*.part*"))
    printed = capsys.readouterr().out
    assert "[1/2] a.png done (" in printed and "[2/2] b.png done (" in printed
    assert "finished 2 ok, 0 failed" in printed


def test_run_limit_and_rerun_skips_done_files(
    stubbed: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, out = tmp_path / "drawings", tmp_path / "out"
    make_drawings(root)
    args = ["--drawings", str(root), "--year", "2017", "--out", str(out),
            "--checkpoint-dir", str(tmp_path / "ck")]  # fmt: skip
    assert remote_mod.run([*args, "--limit", "1"]) == 0
    assert len(list(out.rglob("*.npz"))) == 1
    assert remote_mod.run(args) == 0
    assert len(list(out.rglob("*.npz"))) == 2
    assert remote_mod.run(args) == 0 and "nothing to do" in capsys.readouterr().out


def test_run_reports_a_failed_image_and_exits_1(
    stubbed: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from chasm.sam import segment

    def boom(gen: object, image: Path) -> list[dict[str, Any]]:
        raise SamError("unreadable")

    monkeypatch.setattr(segment, "generate_masks_for_image", boom)
    root = tmp_path / "drawings"
    make_drawings(root)
    code = remote_mod.run(["--drawings", str(root), "--year", "2017", "--out", str(tmp_path / "o"),
                           "--checkpoint-dir", str(tmp_path / "ck")])  # fmt: skip
    assert code == 1 and "FAILED SamError: unreadable" in capsys.readouterr().out


def test_run_with_a_missing_year_is_a_clean_error(
    stubbed: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    make_drawings(tmp_path / "drawings")
    code = remote_mod.run(["--drawings", str(tmp_path / "drawings"), "--year", "2020", "--out",
                           str(tmp_path / "o"), "--checkpoint-dir", str(tmp_path)])  # fmt: skip
    assert code == 1 and "2017, 2018" in capsys.readouterr().out


def test_parser_accepts_every_flag_the_cli_builds() -> None:
    from chasm.sam.params import MaskParams

    cmd = remote_sam.pod_command(
        "2017",
        model_type="vit_l",
        limit=5,
        params=MaskParams(
            points_per_side=16,
            pred_iou_thresh=0.9,
            stability_score_thresh=0.7,
            crop_n_layers=0,
            crop_n_points_downscale_factor=1,
        ),
    )
    args = remote_mod.build_parser().parse_args(cmd[3:])
    assert (args.year, args.model_type, args.limit, args.points_per_side) == (
        "2017",
        "vit_l",
        5,
        16,
    )
    assert args.pred_iou_thresh == 0.9 and args.crop_n_points_downscale_factor == 1


def test_download_accepts_a_part_file_that_is_already_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pod was killed after the last byte but before the rename: the server answers 416."""
    import urllib.error

    def opener(url: str, headers: dict[str, str] | None = None, method: str = "GET") -> Any:
        if method == "HEAD":
            return FakeResponse(b"", size=len(BODY))
        raise urllib.error.HTTPError(url, 416, "Range Not Satisfiable", None, None)  # type: ignore[arg-type]

    monkeypatch.setattr(fetch, "_open", opener)
    (tmp_path / "sam_vit_b_01ec64.pth.part").write_bytes(BODY)
    path = fetch.download_checkpoint("vit_b", tmp_path, lambda _: None)
    assert path.read_bytes() == BODY
