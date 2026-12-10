"""Downloaded/processed data must never be committed; code packages must never be ignored.

Regression: an unanchored `data/` rule once hid the code package `src/chasm/data/` from git.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout"
)

MUST_BE_IGNORED = [
    "data/drawings/2017/a.jpg",
    "data/sam_masks/2017/a_SAMMask.npz",
    "data/tool_selections/2017/DATA-a.npz",
    "data/aia.tar.gz",
    "processed_data/tool_selections/2017/DATA-a.npz",
    "processed_data/2017/a-SAM_masks.npz",
    "checkpoints/sam_vit_b_01ec64.pth",
    "remote_jobs/job1/outputs/x.npz",
    "drawings/2017/a.jpg",
    "sam_masks/2017/a.npz",
    "tool_selections/2017/a.npz",
    "weights.pth",
    ".env",
    ".env.local",
    "runs/smoke/final_model.pt",
    "runs/smoke/run.log",
    "src/chasm/gui/static/index.html",
    ".claude/settings.local.json",
]
MUST_BE_TRACKED = [
    "src/chasm/data/npz.py",
    "src/chasm/data/swpc.py",
    "tests/test_data_swpc.py",
    "src/chasm/commands/gui.py",
    "docs/gui-data-formats.md",
    ".env.example",
    "src/chasm/train/trainer.py",
    "src/chasm/commands/train.py",
    "COPYING",
]


def _ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "-q", path], cwd=ROOT, capture_output=True, check=False
    )
    return result.returncode == 0


@pytest.mark.parametrize("path", MUST_BE_IGNORED)
def test_data_paths_are_ignored(path: str) -> None:
    assert _ignored(path), f"{path} would be committed; fix .gitignore"


@pytest.mark.parametrize("path", MUST_BE_TRACKED)
def test_code_paths_are_not_ignored(path: str) -> None:
    assert not _ignored(path), f"{path} is hidden from git by .gitignore"
