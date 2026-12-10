"""Render the bash script that is a Runpod pod's main command.

The script *is* the job and runs without anyone's machine connected. Its exit does NOT stop
billing: Runpod restarts the container and keeps the pod RUNNING (seen on a real failed job). So
every exit path ends by deleting the pod from the inside (`terminate_pod`, an EXIT trap), a
restarted container refuses to re-run a finished job, and the client reaps leftovers
(`chasm job reap`). It records progress to
`status.json` on the volume (see `chasm.compute.jobs`), tees output to `log.txt` and to the pod's
own logs, and enforces `max_hours` itself with `timeout`.

Values (command, env, install requirement) are shell-quoted with `shlex`; JSON is produced by
python3 reading values from environment variables, so no text is ever spliced into JSON or
Python source. The install requirement is exported unexpanded and `${VAR}` references in it are
expanded on the pod, so a token can come from `env` instead of being written into the script.
"""

import re
import shlex

from chasm.compute.jobs import JOBS_DIR, LOG_FILE, OUTPUT_DIR, STATUS_FILE
from chasm.compute.spec import JobSpec

_PREAMBLE = r"""#!/bin/bash
set -u
CHASM_PY=""
for c in python3 python; do  # first interpreter that really runs (skips broken shims)
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import json, os' >/dev/null 2>&1; then
    CHASM_PY="$c"
    break
  fi
done
export CHASM_PY

# write_status STATE EXIT_CODE DETAIL FINISHED(0|1) -- atomic: write a temp file, then rename.
# The phase (install|run) comes from the file $CHASM_PHASE_FILE, which the job itself updates.
write_status() {
  if [ -n "$CHASM_PY" ]; then
    CHASM_S_STATE="$1" CHASM_S_EXIT="$2" CHASM_S_DETAIL="$3" CHASM_S_FINISHED="$4" \
      CHASM_S_PHASE="$(cat "$CHASM_PHASE_FILE" 2>/dev/null)" "$CHASM_PY" - <<'CHASM_PYEOF' || true
import json, os
from datetime import datetime, timezone

e = os.environ
exit_code = e["CHASM_S_EXIT"]
finished = e["CHASM_S_FINISHED"] == "1"
doc = {
    "job_id": e["CHASM_JOB_ID"],
    "state": e["CHASM_S_STATE"],
    "command": e["CHASM_COMMAND_TEXT"],
    "exit_code": int(exit_code) if exit_code != "" else None,
    "started_at": e["CHASM_STARTED_AT"],
    "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if finished else None,
    "detail": e["CHASM_S_DETAIL"] or None,
    "phase": e["CHASM_S_PHASE"] or None,
    "max_hours": float(e["CHASM_MAX_HOURS"]) if e.get("CHASM_MAX_HOURS") else None,
}
path = os.path.join(e["CHASM_JOB_DIR"], "STATUS_FILE_NAME")
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(doc, fh)
os.replace(tmp, path)
CHASM_PYEOF
  else  # no python on the image: minimal, hand-built JSON from values that are safe by construction
    local fin="null" code="null"
    [ "$4" = "1" ] && fin="\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\""
    [ -n "$2" ] && code="$2"
    {
      printf '{"job_id": "%s", "state": "%s", "command": "", ' "$CHASM_JOB_ID" "$1"
      printf '"exit_code": %s, "started_at": "%s", ' "$code" "$CHASM_STARTED_AT"
      printf '"finished_at": %s, "detail": null, "phase": "%s"}\n' "$fin" \
        "$(cat "$CHASM_PHASE_FILE" 2>/dev/null)"
    } > "$CHASM_JOB_DIR/STATUS_FILE_NAME.tmp" &&
      mv "$CHASM_JOB_DIR/STATUS_FILE_NAME.tmp" "$CHASM_JOB_DIR/STATUS_FILE_NAME"
  fi
}
"""

# Runpod does NOT stop billing when the container's command exits: it restarts the container and
# keeps the pod RUNNING (seen on a real failed job). So every exit path ends by deleting the pod
# from the inside, after the final status.json and log are on the volume. Two attempts; each tries
# the REST API (RUNPOD_POD_ID and RUNPOD_API_KEY are injected by Runpod) then runpodctl; then a
# last-resort `stop`, which at least releases the GPU. Never blocks (no sleep-forever fallback).
_EPILOGUE = r"""
note() {
  echo "[chasm] $*"
  echo "[chasm] $*" >> "${CHASM_JOB_DIR:-/dev/null}/LOG_FILE_NAME" 2>/dev/null || true
}

terminate_pod() {
  sync 2>/dev/null || true
  if [ -z "${RUNPOD_POD_ID:-}" ]; then
    note "RUNPOD_POD_ID is not set; cannot stop the pod from inside (the client will reap it)"
    return 0
  fi
  local attempt
  for attempt in 1 2; do
    if [ -n "${RUNPOD_API_KEY:-}" ] && command -v curl >/dev/null 2>&1 &&
      curl -fsS -m 30 -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" \
        "API_BASE_URL/pods/$RUNPOD_POD_ID" >/dev/null 2>&1; then
      note "pod $RUNPOD_POD_ID terminated (REST API, attempt $attempt)"
      return 0
    fi
    if command -v runpodctl >/dev/null 2>&1 &&
      runpodctl remove pod "$RUNPOD_POD_ID" >/dev/null 2>&1; then
      note "pod $RUNPOD_POD_ID terminated (runpodctl, attempt $attempt)"
      return 0
    fi
    note "terminating pod $RUNPOD_POD_ID failed (attempt $attempt)"
  done
  if [ -n "${RUNPOD_API_KEY:-}" ] && command -v curl >/dev/null 2>&1 &&
    curl -fsS -m 30 -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" \
      -H "Content-Type: application/json" -d '{"action": "stop"}' \
      "API_BASE_URL/pods/$RUNPOD_POD_ID/action" >/dev/null 2>&1; then
    note "pod $RUNPOD_POD_ID stopped (REST API; terminate failed twice)"
    return 0
  fi
  note "COULD NOT STOP pod $RUNPOD_POD_ID: run 'chasm job reap' or 'chasm job cancel' now"
  return 0
}
trap terminate_pod EXIT
"""

_RUN = r"""
# A restarted container must not redo a finished job (and must not overwrite its final status):
# say so, stop the pod again, leave. The EXIT trap does the stopping.
if [ -f "$CHASM_JOB_DIR/STATUS_FILE_NAME" ] &&
  grep -Eq '"state": ?"(succeeded|failed|cancelled)"' "$CHASM_JOB_DIR/STATUS_FILE_NAME"; then
  note "job already finished (container restarted?); not running it again"
  exit 0
fi

write_status running "" "" 0

CHILD=""
on_term() {
  [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null
  write_status failed 143 "interrupted" 1
  exit 143
}
trap on_term TERM INT

# The job runs in a background subshell so the trap above fires immediately on SIGTERM.
(
  { RUN_PREFIX bash -c "$CHASM_INNER"; } 2>&1 | tee -a "$CHASM_JOB_DIR/LOG_FILE_NAME"
  exit "${PIPESTATUS[0]}"
) &
CHILD=$!
T0=$SECONDS
wait "$CHILD"
RC=$?
trap - TERM INT

if [ "$RC" -eq 0 ]; then
  write_status succeeded 0 "" 1
elif [ -n "${CHASM_TIMEOUT_DETAIL:-}" ] && { [ "$RC" -eq 124 ] ||
  { [ "$RC" -eq 137 ] && [ $((SECONDS - T0)) -ge "${CHASM_TIMEOUT_SECONDS:-999999999}" ]; }; }; then
  # 124: timeout's TERM worked. 137: the job ignored TERM and was KILLed after the grace period.
  write_status failed "$RC" "$CHASM_TIMEOUT_DETAIL" 1
else
  write_status failed "$RC" "exited with code $RC" 1
fi
exit "$RC"
"""


POD_API_BASE = "https://api.runpod.io/v2"  # == chasm.compute.runpod.api.API_BASE (tested)
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _export(name: str, value: str) -> str:
    return f"export {name}={shlex.quote(value)}"


VENV_DIR = "${CHASM_VENV:-/opt/chasm-venv}"  # overridable so tests need no /opt
DEFAULT_PYTHON = "3.13"  # for the venv fallback when the job names none

# Caches go to the container disk, never the network volume (it bills per GB-month and a torch
# download is gigabytes). Rendered before the job's own `env`, so a job can still override them.
CACHE_ENV: dict[str, str] = {
    "UV_CACHE_DIR": "/tmp/uv-cache",
    "PIP_CACHE_DIR": "/tmp/pip-cache",
    "XDG_CACHE_HOME": "/tmp/.cache",
}
TORCH_PROBE = (
    "import torch, torchvision; "
    "print('[chasm] image torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"
)


def _install_command(spec: JobSpec) -> str:
    """Shell that installs "$REQ" (the install requirement, already expanded).

    Plain: `pip install "$REQ"`, or with `python_version` into a uv venv that stays activated.
    Lean (`spec.requirements`): reuse the image's own torch when it imports, installing only the
    chasm wheel (`--no-deps`, ignoring requires-python) and the listed packages; else a uv venv
    gets those plus torch/torchvision.
    """
    python_version = spec.python_version
    if not spec.requirements:
        if python_version is None:
            return 'pip install "$REQ"'
        return (
            "pip install --quiet uv"
            f' && uv venv --python {python_version} "{VENV_DIR}"'
            f' && . "{VENV_DIR}/bin/activate"'
            ' && uv pip install --torch-backend=auto "$REQ"'
        )
    reqs = shlex.join(spec.requirements)
    probe = shlex.quote(TORCH_PROBE)
    image_path = (
        'echo "[chasm] using the image torch; installing only chasm and: ' + reqs + '"'
        ' && pip install --no-cache-dir --no-deps --ignore-requires-python "$REQ"'
        f" && pip install --no-cache-dir {reqs}"
    )
    venv_path = (
        'echo "[chasm] no usable torch in the image; building a Python '
        f'{python_version or DEFAULT_PYTHON} venv"'
        " && pip install --quiet --no-cache-dir uv"
        f' && uv venv --python {python_version or DEFAULT_PYTHON} "{VENV_DIR}"'
        f' && . "{VENV_DIR}/bin/activate"'
        ' && uv pip install --no-deps "$REQ"'
        f" && uv pip install {reqs}"
        " && uv pip install --torch-backend=auto torch torchvision"
    )
    return (
        f'if [ -n "$CHASM_PY" ] && "$CHASM_PY" -c {probe}; then {image_path}; else {venv_path}; fi'
    )


def render_bootstrap(spec: JobSpec, job_id: str) -> str:
    """Return the bash script that runs `spec` as job `job_id` on the pod."""
    job_dir = f"{spec.volume.mount_path.rstrip('/')}/{JOBS_DIR}/{job_id}"
    command_text = shlex.join(spec.command)

    # `bash -c` body: optional install, then the command. Both live under one `timeout`.
    inner_parts: list[str] = []
    mount = spec.volume.mount_path.rstrip("/")
    if spec.clean_volume_cache:
        inner_parts.append(
            f'if [ ! -e "{mount}/.cache-cleaned" ]; then '
            f'echo "[chasm] removing the old package cache {mount}/.cache (once)"; '
            f'rm -rf "{mount}/.cache"; touch "{mount}/.cache-cleaned"; fi'
        )
    if spec.install:
        inner_parts.append(
            'REQ="$CHASM_INSTALL"; '
            'if [ -n "$CHASM_PY" ]; then '
            'REQ="$("$CHASM_PY" -c \'import os,sys; print(os.path.expandvars(sys.argv[1]))\' '
            '"$CHASM_INSTALL")"; fi; ' + _install_command(spec)
        )
        inner_parts.append('echo run > "$CHASM_PHASE_FILE"')
    inner_parts.append(command_text)
    inner = " && ".join(inner_parts)

    lines = [_PREAMBLE.replace("STATUS_FILE_NAME", STATUS_FILE)]
    lines.append(_export("CHASM_JOB_ID", job_id))
    lines.append(_export("CHASM_JOB_DIR", job_dir))
    lines.append(_export("CHASM_JOB_OUTPUT", f"{job_dir}/{OUTPUT_DIR}"))
    lines.append(_export("CHASM_COMMAND_TEXT", command_text))
    lines.append(_export("CHASM_INNER", inner))
    if spec.install:
        lines.append(_export("CHASM_INSTALL", spec.install))
    for key, value in CACHE_ENV.items():
        lines.append(_export(key, value))
    for key, value in spec.env.items():
        if not _ENV_NAME.fullmatch(key):
            raise ValueError(f"invalid environment variable name: {key!r}")
        lines.append(_export(key, value))
    lines.append('mkdir -p "$CHASM_JOB_OUTPUT"')
    lines.append('export CHASM_PHASE_FILE="$(mktemp)"')
    lines.append(f'echo {"install" if spec.install else "run"} > "$CHASM_PHASE_FILE"')
    lines.append('export CHASM_STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"')
    if spec.max_hours is not None:
        lines.append(_export("CHASM_MAX_HOURS", f"{spec.max_hours:g}"))
    lines.append(_EPILOGUE.replace("API_BASE_URL", POD_API_BASE).replace("LOG_FILE_NAME", LOG_FILE))

    run_prefix = ""
    if spec.max_hours is not None:
        seconds = max(1, int(spec.max_hours * 3600))
        run_prefix = f"timeout -k 30 {seconds}"
        lines.append(_export("CHASM_TIMEOUT_SECONDS", str(seconds)))
        lines.append(_export("CHASM_TIMEOUT_DETAIL", f"timed out after {spec.max_hours:g} hours"))

    run = _RUN.replace("STATUS_FILE_NAME", STATUS_FILE).replace("LOG_FILE_NAME", LOG_FILE)
    lines.append(run.replace("RUN_PREFIX", run_prefix))
    return "\n".join(lines)
