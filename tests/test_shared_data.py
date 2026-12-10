"""Standards guard: all dataset I/O lives in `chasm.data`; commands and the GUI only call it.

Why: pickled `.npz` files must only ever be read through the restricted unpickler, and file-name
rules (what is a drawing, what a mask file is called) must have exactly one definition.
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "chasm"
DATA_PKG = SRC / "data"
FORBIDDEN_CALLS = {"np.load", "numpy.load", "pickle.load", "pickle.loads", "np.lib.npyio.load"}
FORBIDDEN_KEYWORDS = {"allow_pickle"}
FORBIDDEN_IMPORTS = {"pickle", "dill", "cloudpickle"}
# Literals that define the shared naming rules; only chasm.data.names may spell them out.
NAMING_LITERALS = ("-SAM_masks.npz", "_SAMMask.npz", "boul_neutl_fd_")


def _modules() -> list[Path]:
    return [p for p in SRC.rglob("*.py") if DATA_PKG not in p.parents]


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else ""


def _is_docstring(tree: ast.Module, node: ast.Constant) -> bool:
    for parent in ast.walk(tree):
        if isinstance(parent, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = parent.body
            if body and isinstance(body[0], ast.Expr) and body[0].value is node:
                return True
    return False


def _problems(tree: ast.Module) -> list[str]:
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _dotted(node.func) in FORBIDDEN_CALLS:
            problems.append(f"line {node.lineno}: {_dotted(node.func)}() (use chasm.data.npz)")
        if isinstance(node, ast.keyword) and node.arg in FORBIDDEN_KEYWORDS:
            problems.append(f"line {node.value.lineno}: {node.arg}= (use chasm.data.npz)")
        if isinstance(node, ast.Import):
            problems += [
                f"line {node.lineno}: import {a.name}"
                for a in node.names
                if a.name.split(".")[0] in FORBIDDEN_IMPORTS
            ]
        if (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] in FORBIDDEN_IMPORTS
        ):
            problems.append(f"line {node.lineno}: from {node.module} import ...")
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and any(lit in node.value for lit in NAMING_LITERALS)
            and not _is_docstring(tree, node)
        ):
            problems.append(f"line {node.lineno}: file-name rule {node.value!r} (use data.names)")
    return problems


@pytest.mark.parametrize("path", _modules(), ids=lambda p: str(p.relative_to(SRC)))
def test_no_private_dataset_io_outside_chasm_data(path: Path) -> None:
    problems = _problems(ast.parse(path.read_text(encoding="utf-8")))
    detail = "\n".join(problems)
    assert not problems, f"{path.relative_to(SRC)} bypasses chasm.data:\n{detail}"


def test_guard_actually_detects_violations() -> None:
    """The guard must fail on a bad module, or a green run proves nothing."""
    bad = ast.parse(
        "import pickle\n"
        "import numpy as np\n"
        'np.load("x.npz", allow_pickle=True)\n'
        'S = "-SAM_masks.npz"\n'
    )
    found = "\n".join(_problems(bad))
    for needle in ("np.load", "allow_pickle", "import pickle", "file-name rule"):
        assert needle in found
    assert _problems(ast.parse('"""-SAM_masks.npz in a docstring is fine."""\nx = 1\n')) == []
