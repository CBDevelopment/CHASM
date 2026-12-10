import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from chasm.compute.base import JobState
from chasm.compute.jobs import LOG_FILE, OUTPUT_DIR, STATUS_FILE, job_key, status_from_json
from chasm.compute.runpod.bootstrap import render_bootstrap
from chasm.compute.spec import JobSpec, VolumeRef

BASH = shutil.which("bash")  # absolute path: on Windows a bare "bash" can resolve to WSL
pytestmark = pytest.mark.skipif(BASH is None, reason="bash not available")

JOB_ID = "20261209-0142-test-a1b2c3"


def _spec(tmp_path: Path, *command: str, **kw: object) -> JobSpec:
    return JobSpec(
        name="test",
        command=command,
        gpu_types=("NVIDIA GeForce RTX 4090",),
        volume=VolumeRef("vol", "EU-RO-1", mount_path=tmp_path.as_posix()),
        **kw,  # type: ignore[arg-type]
    )


def _run(
    spec: JobSpec, tmp_path: Path, *, timeout: float = 60, extra_path: Path | None = None
) -> subprocess.CompletedProcess[str]:
    script = tmp_path / "bootstrap.sh"
    script.write_text(render_bootstrap(spec, JOB_ID), encoding="utf-8", newline="\n")
    env = dict(os.environ)
    path = [str(Path(sys.executable).parent), env.get("PATH", "")]
    if extra_path:
        path.insert(0, str(extra_path))
    env["PATH"] = os.pathsep.join(path)
    # Relative path + cwd: Git Bash mangles Windows backslash paths passed as arguments.
    return subprocess.run(
        [str(BASH), script.name],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        cwd=tmp_path,
    )


def _job_dir(tmp_path: Path) -> Path:
    return tmp_path / job_key(JOB_ID)


def _status(tmp_path: Path):  # type: ignore[no-untyped-def]
    return status_from_json((_job_dir(tmp_path) / STATUS_FILE).read_text(encoding="utf-8"))


def test_success_records_status_log_and_exit_code(tmp_path: Path) -> None:
    result = _run(_spec(tmp_path, "echo", "hi"), tmp_path)
    assert result.returncode == 0
    assert "hi" in result.stdout  # also reaches the pod's own logs
    st = _status(tmp_path)
    assert st.state is JobState.SUCCEEDED
    assert st.exit_code == 0
    assert st.started_at is not None and st.finished_at is not None
    assert "hi" in (_job_dir(tmp_path) / LOG_FILE).read_text()
    assert (_job_dir(tmp_path) / OUTPUT_DIR).is_dir()


def test_failure_propagates_exit_code(tmp_path: Path) -> None:
    result = _run(_spec(tmp_path, "bash", "-c", "exit 7"), tmp_path)
    assert result.returncode == 7
    st = _status(tmp_path)
    assert st.state is JobState.FAILED
    assert st.exit_code == 7
    assert st.detail == "exited with code 7"


def test_command_with_quotes_spaces_and_unicode(tmp_path: Path) -> None:
    tricky = 'it\'s "quoted" $HOME `x` éè ☃'
    result = _run(_spec(tmp_path, "echo", tricky), tmp_path)
    assert result.returncode == 0
    log = (_job_dir(tmp_path) / LOG_FILE).read_text(encoding="utf-8")
    assert tricky in log  # not expanded, not mangled
    # The command text round-trips through JSON without corrupting it.
    raw = (_job_dir(tmp_path) / STATUS_FILE).read_text(encoding="utf-8")
    assert "quoted" in raw
    assert _status(tmp_path).state is JobState.SUCCEEDED


def test_env_and_job_vars_are_exported(tmp_path: Path) -> None:
    spec = _spec(
        tmp_path,
        "bash",
        "-c",
        'echo "$MY_FLAG|$CHASM_JOB_ID|$CHASM_JOB_OUTPUT" > "$CHASM_JOB_OUTPUT/env.txt"',
        env={"MY_FLAG": "a b'c"},
    )
    assert _run(spec, tmp_path).returncode == 0
    out = (_job_dir(tmp_path) / OUTPUT_DIR / "env.txt").read_text().strip()
    assert out == f"a b'c|{JOB_ID}|{_job_dir(tmp_path).as_posix()}/{OUTPUT_DIR}"


def test_running_status_written_before_command(tmp_path: Path) -> None:
    spec = _spec(
        tmp_path, "bash", "-c", 'cp "$CHASM_JOB_DIR/status.json" "$CHASM_JOB_OUTPUT/seen.json"'
    )
    assert _run(spec, tmp_path).returncode == 0
    seen = status_from_json((_job_dir(tmp_path) / OUTPUT_DIR / "seen.json").read_text())
    assert seen.state is JobState.RUNNING
    assert seen.exit_code is None and seen.finished_at is None


def test_max_hours_times_out_and_records_it(tmp_path: Path) -> None:
    spec = _spec(tmp_path, "sleep", "60", max_hours=0.0003)  # ~1 second
    result = _run(spec, tmp_path, timeout=30)
    assert result.returncode == 124
    st = _status(tmp_path)
    assert st.state is JobState.FAILED
    assert st.exit_code == 124
    assert st.detail is not None and st.detail.startswith("timed out after")


def _run_short_grace(spec: JobSpec, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """Run the bootstrap with `timeout -k 30` shortened to `-k 1`, so a KILL takes ~2s, not ~31s."""
    text = render_bootstrap(spec, JOB_ID)
    assert "timeout -k 30 " in text
    script = tmp_path / "bootstrap.sh"
    script.write_text(
        text.replace("timeout -k 30 ", "timeout -k 1 "), encoding="utf-8", newline="\n"
    )
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])
    return subprocess.run(
        [str(BASH), script.name], capture_output=True, text=True, timeout=30, env=env, cwd=tmp_path
    )


def test_max_hours_job_that_ignores_term_is_killed_and_still_reported_as_timeout(
    tmp_path: Path,
) -> None:
    # TERM is ignored, so `timeout` has to KILL after the grace period: the shell sees 137, not 124.
    ignore_term = 'trap "" TERM; while true; do sleep 0.2; done'
    spec = _spec(tmp_path, "bash", "-c", ignore_term, max_hours=0.0003)  # ~1 second
    result = _run_short_grace(spec, tmp_path)
    assert result.returncode == 137
    st = _status(tmp_path)
    assert st.state is JobState.FAILED
    assert st.exit_code == 137
    assert st.detail is not None and st.detail.startswith("timed out after")


def test_exit_137_before_the_deadline_is_not_reported_as_a_timeout(tmp_path: Path) -> None:
    # e.g. the job was OOM-killed long before max_hours: 137 alone must not read as "timed out".
    spec = _spec(tmp_path, "bash", "-c", "exit 137", max_hours=1)
    result = _run(spec, tmp_path)
    assert result.returncode == 137
    st = _status(tmp_path)
    assert st.state is JobState.FAILED
    assert st.detail == "exited with code 137"


def test_max_hours_does_not_interfere_when_fast(tmp_path: Path) -> None:
    result = _run(_spec(tmp_path, "echo", "ok", max_hours=1), tmp_path)
    assert result.returncode == 0
    assert _status(tmp_path).state is JobState.SUCCEEDED


def _fake_pip(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    pip = bin_dir / "pip"
    pip.write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > "{tmp_path.as_posix()}/pip_args.txt"\n')
    pip.chmod(0o755)
    return bin_dir


def test_install_runs_pip_with_expanded_env_reference(tmp_path: Path) -> None:
    spec = _spec(
        tmp_path,
        "echo",
        "run",
        install="chasm @ git+https://${FAKE_TOKEN}@example.com/repo.git",
        env={"FAKE_TOKEN": "tok123"},
    )
    result = _run(spec, tmp_path, extra_path=_fake_pip(tmp_path))
    assert result.returncode == 0
    args = (tmp_path / "pip_args.txt").read_text().split("\n")
    assert args[:2] == ["install", "chasm @ git+https://tok123@example.com/repo.git"]
    assert "tok123" not in (_job_dir(tmp_path) / STATUS_FILE).read_text()


def test_failed_install_is_visible_and_skips_command(tmp_path: Path) -> None:
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    pip = bin_dir / "pip"
    pip.write_text("#!/bin/bash\nexit 3\n")
    pip.chmod(0o755)
    spec = _spec(tmp_path, "touch", f"{tmp_path.as_posix()}/ran", install="whatever")
    result = _run(spec, tmp_path, extra_path=bin_dir)
    assert result.returncode == 3
    assert not (tmp_path / "ran").exists()
    assert _status(tmp_path).state is JobState.FAILED


def test_no_install_means_pip_is_not_called(tmp_path: Path) -> None:
    assert (
        _run(_spec(tmp_path, "echo", "x"), tmp_path, extra_path=_fake_pip(tmp_path)).returncode == 0
    )
    assert not (tmp_path / "pip_args.txt").exists()


def test_no_leftover_temp_files(tmp_path: Path) -> None:
    _run(_spec(tmp_path, "echo", "x"), tmp_path)
    assert sorted(p.name for p in _job_dir(tmp_path).iterdir()) == [
        LOG_FILE,
        OUTPUT_DIR,
        STATUS_FILE,
    ]


def test_secret_env_only_appears_in_an_export_line(tmp_path: Path) -> None:
    secret = "s3cr3t-value-123"
    spec = _spec(tmp_path, "echo", "hi", env={"API_TOKEN": secret})
    script = render_bootstrap(spec, JOB_ID)
    hits = [line for line in script.splitlines() if secret in line]
    assert len(hits) == 1 and hits[0].startswith("export API_TOKEN=")
    assert _run(spec, tmp_path).returncode == 0
    assert secret not in (_job_dir(tmp_path) / STATUS_FILE).read_text()
    assert secret not in (_job_dir(tmp_path) / LOG_FILE).read_text()


def test_invalid_env_name_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid environment variable name"):
        render_bootstrap(_spec(tmp_path, "echo", env={"BAD NAME": "x"}), JOB_ID)


def _fake_uv_tools(tmp_path: Path) -> Path:
    """pip + uv stand-ins that record how they were called and where the venv got activated."""
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    log = tmp_path.as_posix() + "/tools.log"
    (bin_dir / "pip").write_text(f'#!/bin/bash\necho "pip $*" >> "{log}"\n')
    (bin_dir / "uv").write_text(
        "#!/bin/bash\n"
        f'echo "uv $* [active=${{CHASM_FAKE_ACTIVE:-no}}]" >> "{log}"\n'
        'if [ "$1" = venv ]; then mkdir -p "$4/bin"; '
        "echo 'export CHASM_FAKE_ACTIVE=yes' > \"$4/bin/activate\"; fi\n"
    )
    for tool in ("pip", "uv"):
        (bin_dir / tool).chmod(0o755)
    return bin_dir


def test_python_version_installs_into_a_uv_venv_and_runs_the_command_in_it(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    spec = _spec(
        tmp_path,
        "bash",
        "-c",
        f'echo "cmd active=$CHASM_FAKE_ACTIVE" >> "{tmp_path.as_posix()}/tools.log"',
        install="chasm-2026[ml] @ file:///workspace/wheels/ab12cd34/chasm-0.1-py3-none-any.whl",
        python_version="3.13",
        env={"CHASM_VENV": venv.as_posix()},
    )
    result = _run(spec, tmp_path, extra_path=_fake_uv_tools(tmp_path))
    assert result.returncode == 0, result.stdout
    lines = (tmp_path / "tools.log").read_text().splitlines()
    assert lines[0] == "pip install --quiet uv"
    assert lines[1].startswith(f"uv venv --python 3.13 {venv.as_posix()}")
    assert lines[2] == (
        "uv pip install --torch-backend=auto "
        "chasm-2026[ml] @ file:///workspace/wheels/ab12cd34/chasm-0.1-py3-none-any.whl "
        "[active=yes]"
    )
    assert lines[3] == "cmd active=yes"  # the job command sees the venv


def test_without_python_version_pip_install_is_unchanged(tmp_path: Path) -> None:
    spec = _spec(tmp_path, "echo", "x", install="pkg")
    _run(spec, tmp_path, extra_path=_fake_uv_tools(tmp_path))
    assert (tmp_path / "tools.log").read_text().splitlines() == ["pip install pkg"]


def test_python_version_is_validated() -> None:
    with pytest.raises(ValueError, match="python_version"):
        JobSpec(
            name="t",
            command=("x",),
            gpu_types=("g",),
            volume=VolumeRef("v", "EU-RO-1"),
            python_version="3.13; rm -rf /",
        )


# ---- the pod stops itself (Runpod keeps a pod RUNNING after the command exits) ---------------

POD_ENV = {"RUNPOD_POD_ID": "pod123", "RUNPOD_API_KEY": "rpa_key_value_1234567890"}


def _tools(tmp_path: Path, **scripts: str) -> Path:
    """Fake executables in tmp/fakebin; each one appends its argv to tmp/calls.log."""
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path.as_posix() + "/calls.log"
    for name, body in scripts.items():
        tool = bin_dir / name
        tool.write_text(f'#!/bin/bash\necho "{name} $*" >> "{log}"\n{body}\n')
        tool.chmod(0o755)
    return bin_dir


def _calls(tmp_path: Path) -> list[str]:
    path = tmp_path / "calls.log"
    return path.read_text().splitlines() if path.exists() else []


def _log(tmp_path: Path) -> str:
    return (_job_dir(tmp_path) / LOG_FILE).read_text(encoding="utf-8")


def test_script_deletes_its_own_pod_via_rest_after_success(tmp_path: Path) -> None:
    tools = _tools(tmp_path, curl="exit 0")
    result = _run(_spec(tmp_path, "echo", "x", env=POD_ENV), tmp_path, extra_path=tools)
    assert result.returncode == 0
    [call] = _calls(tmp_path)
    assert call.startswith("curl") and "-X DELETE" in call
    assert "https://api.runpod.io/v2/pods/pod123" in call
    assert "terminated (REST API" in _log(tmp_path)
    assert _status(tmp_path).state is JobState.SUCCEEDED  # status written before the pod dies


def test_status_is_final_before_the_termination_call(tmp_path: Path) -> None:
    seen = tmp_path.as_posix() + "/status_at_termination.json"
    tools = _tools(tmp_path, curl=f'cp "{(_job_dir(tmp_path) / STATUS_FILE).as_posix()}" "{seen}"')
    _run(_spec(tmp_path, "bash", "-c", "exit 4", env=POD_ENV), tmp_path, extra_path=tools)
    at_kill = status_from_json(Path(seen).read_text())
    assert at_kill.state is JobState.FAILED and at_kill.exit_code == 4 and at_kill.finished_at


def test_failed_job_and_timeout_also_terminate_the_pod(tmp_path: Path) -> None:
    tools = _tools(tmp_path, curl="exit 0")
    _run(_spec(tmp_path, "bash", "-c", "exit 9", env=POD_ENV), tmp_path, extra_path=tools)
    assert any("-X DELETE" in c for c in _calls(tmp_path))
    (tmp_path / "calls.log").unlink()
    shutil.rmtree(_job_dir(tmp_path))
    spec = _spec(tmp_path, "sleep", "60", max_hours=0.0003, env=POD_ENV)
    assert _run(spec, tmp_path, timeout=30, extra_path=tools).returncode == 124
    assert any("-X DELETE" in c for c in _calls(tmp_path))


def test_falls_back_to_runpodctl_when_rest_fails(tmp_path: Path) -> None:
    tools = _tools(tmp_path, curl="exit 22", runpodctl="exit 0")
    _run(_spec(tmp_path, "echo", "x", env=POD_ENV), tmp_path, extra_path=tools)
    calls = _calls(tmp_path)
    assert calls[0].startswith("curl") and calls[1] == "runpodctl remove pod pod123"
    assert "terminated (runpodctl, attempt 1)" in _log(tmp_path)


def test_every_method_failing_is_tried_twice_then_stop_then_exit(tmp_path: Path) -> None:
    tools = _tools(tmp_path, curl="exit 22", runpodctl="exit 1")
    result = _run(_spec(tmp_path, "echo", "x", env=POD_ENV), tmp_path, extra_path=tools)
    assert result.returncode == 0  # never hangs; the job's own result is unchanged
    calls = _calls(tmp_path)
    assert [c.split()[0] for c in calls] == ["curl", "runpodctl"] * 2 + ["curl"]
    assert '{"action": "stop"}' in calls[-1] and "/pods/pod123/action" in calls[-1]
    log = _log(tmp_path)
    assert "failed (attempt 2)" in log and "COULD NOT STOP pod pod123" in log
    assert "chasm job reap" in log


def test_stop_is_the_last_resort_when_only_it_works(tmp_path: Path) -> None:
    tools = _tools(tmp_path, curl='case "$*" in *action*) exit 0;; *) exit 22;; esac')
    _run(_spec(tmp_path, "echo", "x", env=POD_ENV), tmp_path, extra_path=tools)
    assert "stopped (REST API; terminate failed twice)" in _log(tmp_path)


def test_api_key_is_never_written_to_the_log(tmp_path: Path) -> None:
    tools = _tools(tmp_path, curl="exit 22", runpodctl="exit 1")
    _run(_spec(tmp_path, "echo", "x", env=POD_ENV), tmp_path, extra_path=tools)
    assert POD_ENV["RUNPOD_API_KEY"] not in _log(tmp_path)
    assert POD_ENV["RUNPOD_API_KEY"] not in (_job_dir(tmp_path) / STATUS_FILE).read_text()


def test_without_a_pod_id_it_says_so_and_calls_nothing(tmp_path: Path) -> None:
    tools = _tools(tmp_path, curl="exit 0", runpodctl="exit 0")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNPOD_")}
    assert "RUNPOD_POD_ID" not in env
    result = _run(_spec(tmp_path, "echo", "x"), tmp_path, extra_path=tools)
    assert result.returncode == 0 and _calls(tmp_path) == []
    assert "RUNPOD_POD_ID is not set" in _log(tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows terminate() skips shell traps")
def test_a_signal_still_writes_status_then_terminates(tmp_path: Path) -> None:
    tools = _tools(tmp_path, curl="exit 0")
    script = tmp_path / "bootstrap.sh"
    spec = _spec(tmp_path, "sleep", "30", env=POD_ENV)
    script.write_text(render_bootstrap(spec, JOB_ID), encoding="utf-8", newline="\n")
    env = {**os.environ, "PATH": os.pathsep.join([str(tools), os.environ["PATH"]])}
    proc = subprocess.Popen([str(BASH), script.name], cwd=tmp_path, env=env, text=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
    status_file = _job_dir(tmp_path) / STATUS_FILE
    for _ in range(100):
        if status_file.exists():
            break
        time.sleep(0.1)
    proc.terminate()
    proc.wait(timeout=30)
    assert _status(tmp_path).state is JobState.FAILED
    assert any("-X DELETE" in c for c in _calls(tmp_path))


def test_restarted_container_does_not_rerun_a_finished_job(tmp_path: Path) -> None:
    tools = _tools(tmp_path, curl="exit 0")
    ran = tmp_path.as_posix() + "/ran.txt"
    spec = _spec(tmp_path, "bash", "-c", f'echo run >> "{ran}"; exit 2', env=POD_ENV)
    _run(spec, tmp_path, extra_path=tools)
    first = (_job_dir(tmp_path) / STATUS_FILE).read_text()
    (tmp_path / "calls.log").unlink()
    result = _run(spec, tmp_path, extra_path=tools)  # Runpod restarts the container
    assert result.returncode == 0
    assert Path(ran).read_text().splitlines() == ["run"]  # not run again
    assert (_job_dir(tmp_path) / STATUS_FILE).read_text() == first  # final status untouched
    assert any("-X DELETE" in c for c in _calls(tmp_path))  # but it tries to stop the pod again
    assert "not running it again" in _log(tmp_path)


def test_a_running_status_from_a_dead_container_is_rerun(tmp_path: Path) -> None:
    job = _job_dir(tmp_path)
    job.mkdir(parents=True)
    (job / STATUS_FILE).write_text('{"job_id": "x", "state": "running", "started_at": "t"}')
    assert _run(_spec(tmp_path, "echo", "again"), tmp_path).returncode == 0
    assert _status(tmp_path).state is JobState.SUCCEEDED


def test_script_text_carries_the_trap_and_the_restart_guard(tmp_path: Path) -> None:
    script = render_bootstrap(_spec(tmp_path, "echo", "x"), JOB_ID)
    assert "trap terminate_pod EXIT" in script
    assert "DELETE" in script and "runpodctl remove pod" in script and '"action": "stop"' in script
    assert "sleep infinity" not in script
    assert script.index("not running it again") < script.index("write_status running")


def test_api_base_matches_the_client() -> None:
    from chasm.compute.runpod import api, bootstrap

    assert bootstrap.POD_API_BASE == api.API_BASE


# ---- phases, caches, lean install --------------------------------------------------------


def test_failed_install_records_phase_install_and_failed_command_phase_run(tmp_path: Path) -> None:
    tools = _tools(tmp_path, pip="exit 3")
    _run(_spec(tmp_path, "echo", "x", install="pkg"), tmp_path, extra_path=tools)
    st = _status(tmp_path)
    assert (st.state, st.exit_code, st.phase) == (JobState.FAILED, 3, "install")
    shutil.rmtree(_job_dir(tmp_path))
    _tools(tmp_path, pip="exit 0")
    _run(_spec(tmp_path, "bash", "-c", "exit 5", install="pkg"), tmp_path, extra_path=tools)
    st = _status(tmp_path)
    assert (st.exit_code, st.phase) == (5, "run")


def test_no_install_is_phase_run_and_timeout_during_install_is_phase_install(
    tmp_path: Path,
) -> None:
    _run(_spec(tmp_path, "bash", "-c", "exit 1"), tmp_path)
    assert _status(tmp_path).phase == "run"
    shutil.rmtree(_job_dir(tmp_path))
    tools = _tools(tmp_path, pip="sleep 60")
    spec = _spec(tmp_path, "echo", "x", install="pkg", max_hours=0.0003)
    _run(spec, tmp_path, timeout=30, extra_path=tools)
    st = _status(tmp_path)
    assert st.exit_code == 124 and st.phase == "install"
    assert st.detail is not None and st.detail.startswith("timed out")


def test_caches_are_pointed_at_the_container_disk(tmp_path: Path) -> None:
    script = render_bootstrap(_spec(tmp_path, "echo", "x"), JOB_ID)
    for line in (
        "export UV_CACHE_DIR=/tmp/uv-cache",
        "export PIP_CACHE_DIR=/tmp/pip-cache",
        "export XDG_CACHE_HOME=/tmp/.cache",
    ):
        assert line in script.splitlines()
    assert script.index("export UV_CACHE_DIR") < script.index("export CHASM_JOB_ID") + 10_000


def test_job_env_can_override_a_cache_dir(tmp_path: Path) -> None:
    script = render_bootstrap(_spec(tmp_path, "echo", env={"UV_CACHE_DIR": "/elsewhere"}), JOB_ID)
    lines = script.splitlines()
    assert lines.index("export UV_CACHE_DIR=/elsewhere") > lines.index(
        "export UV_CACHE_DIR=/tmp/uv-cache"
    )


LEAN = ("numpy", "pillow", "opencv-python-headless", "segment-anything")
WHEEL = "chasm-2026[remote-sam] @ file:///workspace/wheels/ab12cd34/chasm-0.1-py3-none-any.whl"


def _fake_torch(tmp_path: Path) -> dict[str, str]:
    mods = tmp_path / "fake_site"
    for name in ("torch", "torchvision"):
        (mods / name).mkdir(parents=True, exist_ok=True)
        (mods / name / "__init__.py").write_text(
            "__version__ = '0'\n"
            "class cuda:\n    @staticmethod\n    def is_available(): return True\n"
        )
    return {"PYTHONPATH": str(mods)}


def test_lean_install_with_image_torch_uses_pip_no_deps_and_no_venv(tmp_path: Path) -> None:
    tools = _tools(tmp_path, pip="exit 0", uv="exit 0")
    spec = _spec(tmp_path, "echo", "x", install=WHEEL, requirements=LEAN, env=_fake_torch(tmp_path))
    result = _run(spec, tmp_path, extra_path=tools)
    assert result.returncode == 0, result.stdout
    calls = _calls(tmp_path)
    assert calls == [
        f"pip install --no-cache-dir --no-deps --ignore-requires-python {WHEEL}",
        "pip install --no-cache-dir " + " ".join(LEAN),
    ]
    assert "image torch" in _log(tmp_path) and "cuda available: True" in _log(tmp_path)


def test_lean_install_without_torch_builds_a_venv_and_installs_torch(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    tools = _tools(
        tmp_path,
        pip="exit 0",
        uv='if [ "$1" = venv ]; then mkdir -p "$4/bin"; : > "$4/bin/activate"; fi',
    )
    broken = tmp_path / "broken_site" / "torch"  # shadows any real torch with one that fails
    broken.mkdir(parents=True)
    (broken / "__init__.py").write_text("raise ImportError('no torch here')")
    env = {"CHASM_VENV": venv.as_posix(), "PYTHONPATH": str(broken.parent)}
    spec = _spec(tmp_path, "echo", "x", install=WHEEL, requirements=LEAN, env=env)
    result = _run(spec, tmp_path, extra_path=tools)
    assert result.returncode == 0, result.stdout
    calls = _calls(tmp_path)
    assert calls[0] == "pip install --quiet --no-cache-dir uv"
    assert calls[1] == f"uv venv --python 3.13 {venv.as_posix()}"
    assert calls[2] == f"uv pip install --no-deps {WHEEL}"
    assert calls[3] == "uv pip install " + " ".join(LEAN)
    assert calls[4] == "uv pip install --torch-backend=auto torch torchvision"
    assert not any("--ignore-requires-python" in c for c in calls)


def test_lean_script_never_uses_the_heavy_extras_or_the_volume_for_caches(tmp_path: Path) -> None:
    script = render_bootstrap(
        _spec(tmp_path, "echo", "x", install=WHEEL, requirements=LEAN), JOB_ID
    )
    assert "[ml]" not in script and "matplotlib" not in script
    assert "/workspace/.cache" not in script.replace("/workspace/.cache-cleaned", "")


def test_requirements_need_an_install() -> None:
    with pytest.raises(ValueError, match="requirements"):
        JobSpec(
            name="t",
            command=("x",),
            gpu_types=("g",),
            volume=VolumeRef("v", "EU-RO-1"),
            requirements=("numpy",),
        )


def test_old_volume_cache_is_removed_once(tmp_path: Path) -> None:
    junk = tmp_path / ".cache" / "uv" / "x"
    junk.mkdir(parents=True)
    (junk / "f").write_text("data")
    spec = _spec(tmp_path, "echo", "x", clean_volume_cache=True)
    assert _run(spec, tmp_path).returncode == 0
    assert not (tmp_path / ".cache").exists() and (tmp_path / ".cache-cleaned").exists()
    shutil.rmtree(_job_dir(tmp_path))
    (tmp_path / ".cache").mkdir()  # something new there is left alone: the marker says "done"
    assert _run(spec, tmp_path).returncode == 0
    assert (tmp_path / ".cache").exists()


def test_cache_is_untouched_unless_asked(tmp_path: Path) -> None:
    (tmp_path / ".cache").mkdir()
    assert _run(_spec(tmp_path, "echo", "x"), tmp_path).returncode == 0
    assert (tmp_path / ".cache").exists()
