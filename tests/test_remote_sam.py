"""One year of SAM on Runpod: what gets uploaded, shipped and run. No network, no pods."""

import hashlib
import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from chasm.compute import ComputeError, VolumeRef
from chasm.compute import remote_common as rc
from chasm.compute import remote_sam as rs
from chasm.compute.runpod.backend import expand_placeholders
from chasm.sam.params import MaskParams

VOLUME = VolumeRef("vol", "EU-RO-1")


class FakeUploader:
    def __init__(self, existing: set[str] | None = None) -> None:
        self.existing = existing or set()
        self.files: list[tuple[str, bool]] = []
        self.dirs: list[tuple[Path, str, Any]] = []

    def object_exists(self, key: str) -> bool:
        return key in self.existing

    def upload_file(
        self, local: Path, key: str, *, force: bool = False, on_progress: Any = None
    ) -> str:
        self.files.append((key, force))
        return "uploaded"

    def upload_dir(
        self,
        local_dir: Path,
        prefix: str,
        *,
        include: Callable[[Path], bool] | None = None,
        force: bool = False,
        on_progress: Any = None,
    ) -> str:
        self.dirs.append((local_dir, prefix, include))
        return "done"


def drawings(tmp_path: Path) -> Path:
    root = tmp_path / "drawings"
    (root / "2017").mkdir(parents=True)
    (root / "2017" / "a.png").write_bytes(b"a" * 10)
    (root / "2017" / "b.JPG").write_bytes(b"b" * 5)
    (root / "2017" / "notes.txt").write_bytes(b"ignored")
    (root / "2018").mkdir()
    (root / "2018" / "c.png").write_bytes(b"c")
    return root


# ---- the drawings -----------------------------------------------------------------------


def test_plan_counts_only_that_years_images(tmp_path: Path) -> None:
    plan = rs.plan_drawings_upload(drawings(tmp_path), "2017")
    assert (plan.files, plan.total_bytes, plan.prefix) == (2, 15, "data/drawings/2017")
    assert plan.source == tmp_path / "drawings" / "2017"


def test_plan_missing_year_lists_the_years_there(tmp_path: Path) -> None:
    with pytest.raises(ComputeError, match="2017, 2018"):
        rs.plan_drawings_upload(drawings(tmp_path), "2019")


def test_plan_empty_year_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "2020").mkdir()
    with pytest.raises(ComputeError, match="No drawing images"):
        rs.plan_drawings_upload(tmp_path, "2020")


def test_upload_drawings_uses_the_year_prefix_and_an_image_filter(tmp_path: Path) -> None:
    up = FakeUploader()
    plan = rs.plan_drawings_upload(drawings(tmp_path), "2018")
    rs.upload_drawings(up, plan)
    [(src, prefix, include)] = up.dirs
    assert (src.name, prefix) == ("2018", "data/drawings/2018")
    assert include is not None and include(Path("x.png")) and not include(Path("x.txt"))


# ---- the wheel --------------------------------------------------------------------------


def make_wheel(tmp_path: Path, content: bytes = b"wheel-bytes") -> Path:
    path = tmp_path / "chasm_2026-0.1.0-py3-none-any.whl"
    path.write_bytes(content)
    return path


def test_describe_wheel_key_and_requirement(tmp_path: Path) -> None:
    path = make_wheel(tmp_path)
    sha8 = hashlib.sha256(b"wheel-bytes").hexdigest()[:8]
    wheel = rs.describe_wheel(path)
    assert wheel.sha8 == sha8 and wheel.size == len(b"wheel-bytes")
    assert wheel.key == f"wheels/{sha8}/chasm_2026-0.1.0-py3-none-any.whl"
    assert wheel.requirement == (
        f"chasm-2026[remote-sam] @ file:///workspace/wheels/{sha8}/chasm_2026-0.1.0-py3-none-any.whl"
    )


def test_describe_wheel_follows_the_mount(tmp_path: Path) -> None:
    assert (
        "file:///vol/wheels/" in rs.describe_wheel(make_wheel(tmp_path), mount="/vol/").requirement
    )


def test_requirement_is_valid_pep508() -> None:
    packaging = pytest.importorskip("packaging.requirements")
    req = packaging.Requirement(
        "chasm-2026[remote-sam] @ file:///workspace/wheels/ab12cd34/chasm_2026-0.1.0-py3-none-any.whl"
    )
    assert req.name == "chasm-2026" and req.extras == {"remote-sam"}
    assert req.url is not None and req.url.startswith("file:///workspace/wheels/")


def test_ship_wheel_skips_when_present_and_uploads_when_not(tmp_path: Path) -> None:
    wheel = rs.describe_wheel(make_wheel(tmp_path))
    present = FakeUploader({wheel.key})
    assert rs.ship_wheel(present, wheel) == "skipped" and present.files == []
    absent = FakeUploader()
    assert rs.ship_wheel(absent, wheel) == "uploaded"
    assert absent.files == [(wheel.key, True)]


def fake_runner(
    out_dir: Path, *, code: int = 0, wheels: int = 1, stderr: str = ""
) -> tuple[rs.Runner, list[Sequence[str]]]:
    calls: list[Sequence[str]] = []

    def run(argv: Sequence[str]) -> "subprocess.CompletedProcess[str]":
        calls.append(argv)
        for i in range(wheels if code == 0 else 0):
            (out_dir / f"chasm_2026-0.1.{i}-py3-none-any.whl").write_bytes(b"w")
        return subprocess.CompletedProcess(argv, code, "", stderr)

    return run, calls


def test_build_wheel_runs_uv_build_into_the_out_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/uv")
    out = tmp_path / "out"
    runner, calls = fake_runner(out)
    wheel = rs.build_wheel(tmp_path, out, runner=runner)
    assert wheel.suffix == ".whl"
    assert calls == [["/usr/bin/uv", "build", "--wheel", "--out-dir", str(out), str(tmp_path)]]


def test_build_wheel_failure_shows_the_tail_of_the_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/uv")
    runner, _ = fake_runner(tmp_path / "o", code=2, stderr="boom: hatch config broken")
    with pytest.raises(ComputeError, match=r"(?s)exit 2.*hatch config broken"):
        rs.build_wheel(tmp_path, tmp_path / "o", runner=runner)


def test_build_wheel_needs_exactly_one_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/uv")
    runner, _ = fake_runner(tmp_path / "o", wheels=0)
    with pytest.raises(ComputeError, match="found 0"):
        rs.build_wheel(tmp_path, tmp_path / "o", runner=runner)


def test_without_uv_falls_back_to_python_m_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(rc, "_has_build", lambda: True)
    cmd = rc._build_command(tmp_path, tmp_path / "o")
    assert cmd[1:4] == ["-m", "build", "--wheel"]


def test_without_uv_or_build_the_error_says_what_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(rc, "_has_build", lambda: False)
    with pytest.raises(ComputeError, match="needs uv"):
        rc._build_command(tmp_path, tmp_path / "o")


def test_find_project_root_walks_up(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "chasm-2026"\n')
    deep = tmp_path / "a" / "b"
    deep.mkdir(parents=True)
    assert rs.find_project_root(deep) == tmp_path.resolve()


def test_find_project_root_in_this_repo() -> None:
    assert (rs.find_project_root() / "pyproject.toml").is_file()


# ---- the pod command --------------------------------------------------------------------


def test_pod_command_is_the_lean_entry_point_with_a_placeholder() -> None:
    cmd = rs.pod_command("2017")
    assert cmd == (
        "python3",
        "-m",
        "chasm.sam.remote",
        "--drawings",
        "/workspace/data/drawings",
        "--year",
        "2017",
        "--out",
        "{output}",
        "--checkpoint-dir",
        "/workspace/checkpoints",
        "--model-type",
        "vit_h",
    )
    assert "chasm sam" not in " ".join(cmd) and "bash" not in cmd
    spec = rs.make_spec(VOLUME, cmd, ["NVIDIA A40"], requirement="r", max_hours=4)
    assert expand_placeholders(cmd, spec, "JOB1")[8] == "/workspace/jobs/JOB1/outputs"


def test_pod_command_limit_model_and_non_default_mask_params() -> None:
    cmd = rs.pod_command(
        "2018",
        model_type="vit_b",
        limit=3,
        params=MaskParams(points_per_side=16, crop_n_layers=0),
    )
    assert cmd[cmd.index("--model-type") + 1] == "vit_b"
    assert cmd[cmd.index("--limit") + 1] == "3"
    assert cmd[-4:] == ("--points-per-side", "16", "--crop-n-layers", "0")
    assert "--pred-iou-thresh" not in cmd  # defaults are not repeated


def test_pod_command_defaults_pass_no_mask_flags() -> None:
    assert rs.mask_flags(MaskParams()) == ()


@pytest.mark.parametrize("year", ["17", "2017; rm -rf /", "../2017", ""])
def test_pod_command_rejects_a_bad_year(year: str) -> None:
    with pytest.raises(ComputeError, match="four-digit year"):
        rs.pod_command(year)


def test_pod_command_rejects_unknown_model() -> None:
    with pytest.raises(ComputeError, match="vit_h, vit_l, vit_b"):
        rs.pod_command("2017", model_type="vit_x; reboot")


def test_make_spec_installs_the_wheel_into_python_313() -> None:
    spec = rs.make_spec(
        VOLUME, ("true",), ["g"], requirement="chasm-2026[remote-sam] @ file:///x.whl", max_hours=2
    )
    assert (
        spec.python_version == "3.13" and spec.install == "chasm-2026[remote-sam] @ file:///x.whl"
    )
    assert spec.max_hours == 2 and spec.name == "sam"


def test_make_spec_is_lean_and_cleans_the_old_volume_cache() -> None:
    spec = rs.make_spec(VOLUME, ("true",), ["g"], requirement="r @ file:///x.whl", max_hours=2)
    assert spec.requirements == rs.LEAN_REQUIREMENTS and spec.clean_volume_cache
    heavy = {"torch", "torchvision", "matplotlib", "pandas", "seaborn", "typer", "rich", "httpx"}
    assert heavy.isdisjoint(spec.requirements)
