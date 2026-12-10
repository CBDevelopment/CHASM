"""A base install (no extras) must start: `chasm --help` may not import an optional package."""

import subprocess
import sys

BLOCKED = (
    "torch",
    "huggingface_hub",
    "safetensors",
    "datasets",
    "torchvision",
    "astropy",
    "cv2",
    "sunpy",
    "aiapy",
    "boto3",
    "segment_anything",
    "drms",
    "pypdfium2",
)

SCRIPT = f"""
import importlib.abc, sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {BLOCKED!r}:
            raise ModuleNotFoundError("blocked: " + name)

sys.meta_path.insert(0, Block())
from typer.testing import CliRunner
from chasm.cli import app

runner = CliRunner()
for args in (["--help"], ["train", "--help"], ["prep", "--help"], ["train", "import", "--help"],
    ["swpc", "download", "--help"], ["sdo", "plan", "--help"], ["sdo", "download", "--help"]):
    result = runner.invoke(app, args)
    assert result.exit_code == 0, (args, result.output, result.exception)
"""


def test_the_cli_starts_without_any_optional_package() -> None:
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0, done.stderr[-1500:]
