"""Every third-party module imported under src/chasm must come from a distribution that
pyproject.toml declares (dependencies or an extra). Guards against code that only works because a
package happens to be installed transitively, like the `click` import that crashed the first
real remote run once typer stopped installing click."""

import ast
import re
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# import name -> declared distribution(s) that provide it. Explicit on purpose: add a line here
# when you add a dependency. Only DIRECTLY declared distributions count (no transitive ones).
IMPORT_TO_DIST: dict[str, tuple[str, ...]] = {
    "aiapy": ("aiapy",),
    "astropy": ("astropy",),
    "boto3": ("boto3",),
    "botocore": ("boto3",),  # installed by boto3; imported for its error types
    "drms": ("drms",),
    "cv2": ("opencv-python-headless", "opencv-python"),
    "fastapi": ("fastapi",),
    "httpx": ("httpx",),
    "huggingface_hub": ("huggingface-hub",),
    "matplotlib": ("matplotlib",),
    "numpy": ("numpy",),
    "pandas": ("pandas",),
    "PIL": ("pillow",),
    "pypdfium2": ("pypdfium2",),
    "questionary": ("questionary",),
    "requests": ("requests",),
    "safetensors": ("safetensors",),
    "pydantic": ("pydantic",),
    "rich": ("rich",),
    "segment_anything": ("segment-anything",),
    "seaborn": ("seaborn",),
    "starlette": ("starlette",),
    "sunpy": ("sunpy",),
    "torch": ("torch",),
    "torchvision": ("torchvision",),
    "typer": ("typer",),
    "uvicorn": ("uvicorn",),
}


def declared() -> set[str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    reqs = list(data["dependencies"])
    for extra in data["optional-dependencies"].values():
        reqs += extra
    return {re.split(r"[<>=!~\[ ;]", r, maxsplit=1)[0].lower().replace("_", "-") for r in reqs}


def third_party_imports() -> dict[str, set[str]]:
    """top-level third-party import name -> files that import it (all imports, nested too)."""
    found: dict[str, set[str]] = {}
    for path in (ROOT / "src" / "chasm").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                if top != "chasm" and top not in sys.stdlib_module_names:
                    found.setdefault(top, set()).add(path.relative_to(ROOT).as_posix())
    return found


def test_every_third_party_import_is_declared_in_pyproject() -> None:
    have = declared()
    problems = []
    for name, files in sorted(third_party_imports().items()):
        dists = IMPORT_TO_DIST.get(name)
        if dists is None:
            problems.append(f"{name}: not in IMPORT_TO_DIST (imported by {sorted(files)[:2]})")
        elif not have & set(dists):
            problems.append(f"{name}: needs one of {dists}, none declared (in {sorted(files)[:2]})")
    assert not problems, "\n".join(problems)


def test_no_click_import_anywhere() -> None:
    assert "click" not in third_party_imports()


def _extra(name: str) -> set[str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return {
        re.split(r"[<>=!~\[ ;]", r, maxsplit=1)[0].lower().replace("_", "-")
        for r in data["optional-dependencies"][name]
    }


@pytest.mark.parametrize(
    ("entry", "extra"), [("chasm.sam.remote", "remote-sam"), ("chasm.train.remote", "remote-train")]
)
def test_a_pod_entry_needs_only_its_lean_extra_plus_the_image_torch(entry: str, extra: str) -> None:
    """What a pod installs (the extra) plus torch/torchvision (the image) runs the entry."""
    from tests.test_remote_entry import closure

    _modules, third = closure(entry)
    from_image = {"torch", "torchvision"}
    have = _extra(extra)
    missing = [
        name
        for name in sorted(third - from_image)
        if not have & set(IMPORT_TO_DIST.get(name, (name,)))
    ]
    assert not missing, f"{entry} imports {missing}, which the {extra} extra does not install"
