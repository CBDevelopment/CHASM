"""`chasm job` - provider-neutral remote jobs: submit, watch, fetch results, cancel.

Jobs are fire-and-forget: `submit` returns immediately, the machine runs the command with your
machine off and writes artifacts to storage the provider owns, then exits so billing stops.
`status`, `logs` and `download` read everything back by job id. Any `chasm ...` command can be
the job; the compute layer never looks inside it.

The provider is chosen with `--provider` (default: $CHASM_PROVIDER, else runpod) and reached only
through `chasm.compute.providers`. Provider-specific commands (volumes, uploads, setup) live in
their own group, e.g. `chasm runpod`.

Everything that came from a machine, the provider API or the storage is untrusted text: it goes
through `safe_text` (or `strip_control` for raw logs) before it reaches the terminal.
"""

import dataclasses
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.table import Table

from chasm import ui as _ui
from chasm.compute import ComputeError, JobSpec, JobState, JobStatus, providers
from chasm.compute.audit import AuditError, AuditLog, killswitch_reason, submit_payload
from chasm.compute.base import LaunchBackend, Reaper, ReapItem
from chasm.compute.jobs import valid_job_id
from chasm.secrets import redact
from chasm.ui import (
    JsonOpt,
    confirm_or_fail,
    console_for,
    emit_json,
    fail,
    guard_output,
    help_when_bare,
    human_size,
    iso,
    printable,
    safe_text,
    strip_control,
    warn,
)
from chasm.ui import out as _out

console = _out
log = logging.getLogger(__name__)
app = typer.Typer(help="Run jobs on a remote compute provider and fetch results.")


@app.callback(invoke_without_command=True)
def _group(ctx: typer.Context) -> None:
    help_when_bare(ctx)


ProviderOpt = Annotated[
    str | None,
    typer.Option(
        "--provider",
        help="Compute provider (default: $CHASM_PROVIDER, else runpod).",
        show_default=False,
    ),
]


def get_backend(provider: str | None = None) -> LaunchBackend:
    """The backend for `--provider`; unknown provider exits 2, other failures exit 1."""
    try:
        providers.resolve_name(provider)
    except providers.UnknownProviderError as exc:
        raise fail(str(exc), 2) from exc
    try:
        return providers.get_backend(provider)
    except ImportError as exc:
        raise fail(f"Missing dependency ({exc.name}). Run: uv sync --extra gpu") from exc
    except ComputeError as exc:
        raise fail(str(exc)) from exc


class Cloud(StrEnum):
    SECURE = "SECURE"
    COMMUNITY = "COMMUNITY"


_STYLE = {
    JobState.PENDING: "yellow",
    JobState.RUNNING: "cyan",
    JobState.SUCCEEDED: "green",
    JobState.FAILED: "red",
    JobState.CANCELLED: "red",
    JobState.UNKNOWN: "dim",
}
DEFAULT_GPUS_ENV = "CHASM_GPU_TYPES"  # comma-separated; GPU ids contain spaces
CloudOpt = Annotated[Cloud, typer.Option(case_sensitive=False, help="Cloud tier.")]


def _check_job_id(value: str) -> str:
    if not valid_job_id(value):
        raise typer.BadParameter(f"not a valid job id: {value!r} (see `chasm job list`)")
    return value


JobIdArg = Annotated[str, typer.Argument(help="From `chasm job list`.", callback=_check_job_id)]
WaitTimeoutOpt = Annotated[
    float | None,
    typer.Option(
        "--timeout",
        min=0.01,
        help="Stop waiting after this many hours. Only stops the wait: the job keeps running "
        "(and billing) until it finishes or you cancel it.",
    ),
]
PollIntervalOpt = Annotated[
    float, typer.Option("--poll-interval", min=1, help="Seconds between status checks.")
]

_sleep = time.sleep  # tests replace these two so waiting never really sleeps
_monotonic = time.monotonic
_MAX_POLL_ERRORS = 3  # consecutive failed status reads before `wait` gives up
_UNKNOWN_GRACE = 3  # polls a just-launched job may report "unknown" before it counts as missing


def _audit() -> AuditLog:
    return AuditLog()


def _finish_audit(
    audit: AuditLog, record_id: str | None, phase: str, payload: dict[str, Any]
) -> None:
    """Record the outcome. The call already happened, so a failed write only warns."""
    if record_id is None:
        return
    try:
        audit.finish(record_id, phase, payload)
    except AuditError as exc:
        warn(f"{exc} (the outcome '{phase}' was not recorded)")


def _state(status: JobStatus) -> str:
    return f"[{_STYLE[status.state]}]{status.state.value}[/{_STYLE[status.state]}]"


def _job_data(s: JobStatus) -> dict[str, Any]:
    """A job as the `jobs[]` / `job status` JSON object. Remote text is control-stripped."""
    return {
        "jobId": strip_control(s.job_id),
        "state": s.state.value,
        "exitCode": s.exit_code,
        "startedAt": iso(s.started_at),
        "finishedAt": iso(s.finished_at),
        "podId": strip_control(s.machine_id) if s.machine_id else None,
        "hourlyCost": s.hourly_cost,
        "detail": strip_control(s.detail) if s.detail is not None else None,
    }


FAILURE_TAIL = 15  # log lines shown when a job did not succeed


def failure_kind(s: JobStatus) -> str:
    """Why a job did not succeed: install-failed, command-failed, timeout, cancelled or unknown."""
    if s.state is JobState.CANCELLED:
        return "cancelled"
    if s.exit_code == 124 or (s.detail or "").startswith("timed out"):
        return "timeout"
    return {"install": "install-failed", "run": "command-failed"}.get(s.phase or "", "unknown")


_KIND_TEXT = {
    "install-failed": "the install step failed (the job's command never ran)",
    "command-failed": "the job's command failed",
    "timeout": "the job hit its --max-hours limit and was stopped",
    "cancelled": "the job was cancelled",
    "unknown": "the job failed (the pod did not say where)",
}


def failure_info(backend: object, s: JobStatus) -> dict[str, Any] | None:
    """What to show for a job that did not succeed, else None.

    The log tail is remote text: control characters stripped, secrets redacted. If the log
    cannot be read (no S3 keys, network) the tail is empty and the job is still reported.
    """
    if s.state not in (JobState.FAILED, JobState.CANCELLED):
        return None
    tail: list[str] = []
    read_log = getattr(backend, "logs", None)
    if read_log is not None:
        try:
            text = read_log(s.job_id, tail=FAILURE_TAIL)
        except (ComputeError, OSError):
            text = ""
        tail = [redact(strip_control(line)) for line in str(text).splitlines()][-FAILURE_TAIL:]
    return {
        "phase": s.phase,
        "exitCode": s.exit_code,
        "kind": failure_kind(s),
        "logTail": tail,
    }


def print_failure(failure: dict[str, Any], job_id: str, con: Any) -> None:
    """Human form of `failure_info`: verdict, last log lines, where to read the rest."""
    code = failure["exitCode"]
    exit_text = f" (exit code {code})" if code is not None else ""
    con.print(f"[red]Failed: {_KIND_TEXT[failure['kind']]}{exit_text}.[/red]")
    tail = failure["logTail"]
    if tail:
        con.print(f"Last {len(tail)} log line(s):")
        for line in tail:
            con.print(f"  | {safe_text(line)}", highlight=False, soft_wrap=True)
    else:
        con.print("[dim](no log lines could be read)[/dim]")
    con.print(f"Full log: chasm job logs {safe_text(job_id)}", highlight=False)


def watchdog(backend: object, s: JobStatus) -> JobStatus:
    """Stop the pod of a job that is over. A finished job's pod must not keep billing.

    Needs no confirmation (it only ends spend for a job that already reported its result) but is
    audited. If the pod cannot be stopped, say how to do it by hand.
    """
    if not s.state.finished or not s.machine_id or not isinstance(backend, Reaper):
        return s
    audit = _audit()
    record_id: str | None = None
    try:
        record_id = audit.begin(
            "job watchdog", {"jobId": s.job_id, "podId": s.machine_id, "state": s.state.value}
        )
    except AuditError as exc:  # stopping spend is never blocked by the log
        warn(f"{exc}. Stopping the pod anyway.")
    try:
        backend.terminate_machine(s.machine_id)
    except ComputeError as exc:
        _finish_audit(audit, record_id, "failed", {"podId": s.machine_id, "error": str(exc)})
        warn(
            f"pod {safe_text(s.machine_id)} is still running after {safe_text(s.job_id)} "
            f"finished and could not be stopped ({exc}). Run `chasm job reap`."
        )
        return s
    _finish_audit(audit, record_id, "cancelled", {"podId": s.machine_id})
    warn(f"pod {safe_text(s.machine_id)} was still running after the job finished: terminated.")
    return dataclasses.replace(s, machine_id=None, hourly_cost=None)


def _cost_range(prices: list[float], count: int, max_hours: float | None) -> tuple[str, str]:
    if not prices:
        return "unknown", "unknown"
    lo, hi = min(prices) * count, max(prices) * count
    rate = f"${lo:.2f}" if lo == hi else f"${lo:.2f}-${hi:.2f}"
    worst = f"up to ${hi * max_hours:.2f} ({max_hours:g} h)" if max_hours else "no cap set"
    return f"{rate}/hr", worst


def resolve_gpus(gpu: list[str] | None) -> list[str]:
    """`--gpu` values, else the comma-separated CHASM_GPU_TYPES; fails if neither is set."""
    gpus = gpu or [g.strip() for g in os.environ.get(DEFAULT_GPUS_ENV, "").split(",") if g.strip()]
    if not gpus:
        raise fail(f"Choose a GPU with --gpu (see `chasm job types`) or set {DEFAULT_GPUS_ENV}.")
    return gpus


@app.command()
def submit(
    command: Annotated[
        list[str],
        typer.Argument(
            metavar="COMMAND",
            help="Command to run on the pod, after `--`. {output} = the job's output dir.",
        ),
    ],
    gpu: Annotated[
        list[str] | None,
        typer.Option(
            "--gpu", "-g", help=f"GPU type id; repeat for fallbacks (or {DEFAULT_GPUS_ENV})."
        ),
    ] = None,
    name: Annotated[str, typer.Option("--name", "-n", help="Short label in the job id.")] = "job",
    count: Annotated[int, typer.Option(min=1, help="GPUs per pod.")] = 1,
    max_hours: Annotated[
        float | None,
        typer.Option(
            min=0.01,
            help="Hard time limit enforced ON the pod (kills the job). Set ~1.5-2x expected.",
            envvar="CHASM_GPU_MAX_HOURS",
        ),
    ] = None,
    cloud: CloudOpt = Cloud.SECURE,
    disk: Annotated[int, typer.Option("--disk", min=10, help="Container disk in GB.")] = 50,
    install: Annotated[
        str | None,
        typer.Option(
            help="pip requirement installed on the pod first. ${VAR} is expanded on the pod.",
            envvar="CHASM_GPU_INSTALL",
        ),
    ] = None,
    no_install: Annotated[
        bool, typer.Option("--no-install", help="Skip install (image already has chasm).")
    ] = False,
    env: Annotated[
        list[str] | None, typer.Option("--env", "-e", help="KEY=VALUE for the job; repeatable.")
    ] = None,
    pass_env: Annotated[
        list[str] | None,
        typer.Option(
            "--pass-env",
            help="Forward a local env var by name (e.g. GITHUB_TOKEN) without typing its value. "
            "Note: it becomes visible in the pod's environment in the Runpod console.",
        ),
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask before launching.")] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show what would launch and its cost; start nothing.")
    ] = False,
    wait_for_job: Annotated[
        bool,
        typer.Option(
            "--wait",
            help="After launching, wait for the job to finish; the exit code mirrors the job.",
        ),
    ] = False,
    wait_timeout: WaitTimeoutOpt = None,
    poll_interval: PollIntervalOpt = 20.0,
    provider: ProviderOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Launch a detached GPU job. Returns immediately with a job id (or use --wait).

    Refuses to launch while the killswitch is on (CHASM_GPU_DISABLE=1 or the file
    $CHASM_HOME/DISABLE_GPU). Every launch is recorded in the audit log under $CHASM_HOME.

    Example (needs CHASM_RUNPOD_VOLUME_ID, CHASM_RUNPOD_DATACENTER and GITHUB_TOKEN set):

    \b
    chasm job submit -g "NVIDIA A40" --max-hours 12 --pass-env GITHUB_TOKEN \\
      --install 'chasm-2026\\[ml] @ git+https://${GITHUB_TOKEN}@github.com/OWNER/REPO.git' \\
      -- chasm sam process-swpc /workspace/data/drawings -o {output} \\
      --checkpoint-dir /workspace/checkpoints
    """
    gpus = resolve_gpus(gpu)
    if command[0] == "chasm" and not install and not no_install:
        raise fail(
            "The pod won't have chasm. Pass --install '<pip requirement>' (or set "
            "CHASM_GPU_INSTALL), or --no-install if your image already has it."
        )
    job_env: dict[str, str] = {}
    for item in env or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise fail(f"--env expects KEY=VALUE, got {item!r}")
        job_env[key] = value
    for var in pass_env or []:
        if var not in os.environ:
            raise fail(f"--pass-env {var}: not set in your environment")
        job_env[var] = os.environ[var]

    backend = get_backend(provider)
    try:
        spec = JobSpec(
            name=name,
            command=tuple(command),
            gpu_types=tuple(gpus),
            volume=backend.config.volume_ref(),
            gpu_count=count,
            cloud="COMMUNITY" if cloud is Cloud.COMMUNITY else "SECURE",
            container_disk_gb=disk,
            install=None if no_install else install,
            env=job_env,
            max_hours=max_hours,
        )
    except ValueError as exc:
        raise fail(str(exc)) from exc

    launch_job(
        backend,
        spec,
        gpus,
        yes=yes,
        dry_run=dry_run,
        wait_for_job=wait_for_job,
        wait_timeout=wait_timeout,
        poll_interval=poll_interval,
        json_out=json_out,
    )


def launch_job(
    backend: LaunchBackend,
    spec: JobSpec,
    gpus: list[str],
    *,
    yes: bool,
    dry_run: bool,
    wait_for_job: bool,
    wait_timeout: float | None,
    poll_interval: float,
    json_out: bool,
    command: str = "job submit",
    extra_plan: dict[str, Any] | None = None,
    extra_rows: list[tuple[str, str]] | None = None,
    prepare: Callable[[], None] | None = None,
    next_steps: Callable[[str], list[str]] | None = None,
    confirm_prompt: str = "Launch this job?",
) -> None:
    """Price, confirm, audit and launch `spec`; the one path every GPU launch goes through.

    `job submit` and `sam process-swpc --remote` both end here, so the cost display, killswitch,
    confirmation and audit record are identical. `prepare` runs after the audit record is
    written and before the pod is created (e.g. uploads); if it raises `ComputeError` nothing
    is launched. `next_steps(job_id)` replaces the default follow-up commands. `command` names
    the JSON envelope and the audit record.
    """
    count, max_hours = spec.gpu_count, spec.max_hours
    prices: list[float] = []
    try:
        offers = {o.id: o for o in backend.gpu_offers(cloud=spec.cloud, availability=False)}
        prices = [p for g in gpus if (o := offers.get(g)) and (p := o.price) is not None]
        unknown = [g for g in gpus if g not in offers]
        if unknown:
            warn(f"Not in the GPU catalog: {', '.join(unknown)}")
    except ComputeError as exc:
        warn(f"Couldn't look up prices ({exc}).")
    rate, worst = _cost_range(prices, count, max_hours)
    con = console_for(json_out, console)
    plan: dict[str, Any] = {
        "dryRun": dry_run,
        "launched": False,
        "jobId": None,
        "podId": None,
        "command": [strip_control(c) for c in spec.command],
        "gpuTypes": [strip_control(g) for g in gpus],
        "gpuCount": count,
        "cloud": spec.cloud,
        "volume": {
            "id": spec.volume.id,
            "datacenter": spec.volume.datacenter,
            "mountPath": spec.volume.mount_path,
        },
        "maxHours": max_hours,
        "pricePerHour": {
            "min": min(prices) * count if prices else None,
            "max": max(prices) * count if prices else None,
        },
        "worstCaseCost": max(prices) * count * max_hours if prices and max_hours else None,
        "hourlyCost": None,
        "wait": None,
    }
    plan.update(extra_plan or {})

    table = Table(show_header=False, title="Job")
    for label, value in (
        ("command", safe_text(" ".join(spec.command))),
        *(extra_rows or []),
        ("GPU (in order)", safe_text(f"{count} x " + ", ".join(gpus))),
        ("cloud", spec.cloud),
        (
            "volume",
            safe_text(f"{spec.volume.id} ({spec.volume.datacenter}) at {spec.volume.mount_path}"),
        ),
        ("price", rate),
        ("worst case", worst),
    ):
        table.add_row(label, value)
    con.print(table)
    if max_hours is None:
        warn("No --max-hours: a hung job keeps billing until it exits or you cancel.")
    if dry_run:
        if json_out:
            emit_json(command, plan)
        raise typer.Exit
    if (reason := killswitch_reason()) is not None:  # checked before anything is recorded
        raise fail(f"GPU launching is disabled: {reason}")
    confirm_or_fail(confirm_prompt, yes, json_mode=json_out)

    audit = _audit()
    try:  # written (and flushed) before the network call: fail closed if it can't be
        record_id = audit.begin(
            command,
            submit_payload(
                spec,
                price_per_hour=(plan["pricePerHour"]["min"], plan["pricePerHour"]["max"]),
                worst_case_cost=plan["worstCaseCost"],
            ),
        )
    except AuditError as exc:
        raise fail(f"{exc}. Not launching without an audit record.") from exc
    try:
        if prepare is not None:
            prepare()
        job_id, pod = backend.launch(spec)
    except (ComputeError, OSError) as exc:
        _finish_audit(audit, record_id, "failed", {"error": str(exc)})
        raise fail(str(exc)) from exc
    _finish_audit(
        audit, record_id, "launched", {"jobId": job_id, "podId": pod.id, "hourlyCost": pod.cost}
    )
    steps = (
        next_steps(job_id)
        if next_steps
        else [f"chasm job {verb} {job_id}" for verb in ("status", "logs", "download", "cancel")]
    )
    launched = {**plan, "launched": True, "jobId": job_id, "podId": pod.id, "hourlyCost": pod.cost}
    if not json_out:
        cost = f" at ${pod.cost:.2f}/hr" if pod.cost is not None else ""
        con.print(
            f"[green]Launched {safe_text(job_id)}[/green] "
            f"(pod {safe_text(pod.id)}{cost}). Runs without your machine."
        )
        if not wait_for_job:
            for step in steps:
                con.print(f"  {step}", markup=False, highlight=False)
    if not wait_for_job:
        if json_out:
            emit_json(command, launched, steps)
        return
    result = _wait_for(
        backend,
        job_id,
        timeout_hours=wait_timeout,
        poll_interval=poll_interval,
        json_mode=json_out,
        unknown_grace=_UNKNOWN_GRACE,
    )
    _report_wait(
        command,
        job_id,
        result,
        json_out,
        launched=launched,
        success_steps=steps,
        backend=backend,
    )


@dataclass
class WaitResult:
    """How a wait ended. `status` is the last state read (None if never read)."""

    outcome: str  # finished | timeout | unknown-job | error
    status: JobStatus | None
    waited_seconds: float
    error: str | None = None


def _wait_for(
    backend: LaunchBackend,
    job_id: str,
    *,
    timeout_hours: float | None,
    poll_interval: float,
    json_mode: bool,
    unknown_grace: int = 0,
) -> WaitResult:
    """Poll until the job finishes. State changes go to stdout (human) or stderr (--json)."""
    progress = _ui.err if json_mode else console
    started = _monotonic()
    deadline = started + timeout_hours * 3600 if timeout_hours is not None else None
    last: JobStatus | None = None
    shown: JobState | None = None
    errors = unknown_polls = 0
    safe_id = safe_text(job_id)
    while True:
        waited = _monotonic() - started
        try:
            current = backend.status(job_id)
        except ComputeError as exc:
            errors += 1
            if errors >= _MAX_POLL_ERRORS:
                return WaitResult("error", last, waited, str(exc))
            warn(f"Couldn't read {safe_id}'s status ({exc}); retrying.")
        else:
            errors = 0
            if current.state is JobState.UNKNOWN:
                unknown_polls += 1
                if unknown_polls > unknown_grace:
                    return WaitResult("unknown-job", current, waited)
            else:
                unknown_polls = 0
                last = current
                if current.state is not shown:
                    shown = current.state
                    progress.print(f"{safe_id}: {_state(current)}", highlight=False)
                if current.state.finished:
                    return WaitResult("finished", watchdog(backend, current), waited)
        if deadline is not None and _monotonic() + poll_interval > deadline:
            return WaitResult("timeout", last, _monotonic() - started)
        _sleep(poll_interval)


def _wait_exit_code(result: WaitResult) -> int:
    if result.outcome == "unknown-job":
        return 2
    if result.outcome == "finished" and result.status and result.status.state is JobState.SUCCEEDED:
        return 0
    return 1


def _report_wait(
    command: str,
    job_id: str,
    result: WaitResult,
    json_mode: bool,
    *,
    launched: dict[str, Any] | None = None,
    success_steps: list[str] | None = None,
    backend: object | None = None,
) -> None:
    """Print the verdict (and the JSON document) and exit with the job's code.

    `success_steps` replaces the default "download the artifacts" follow-up when the job worked.
    """
    code = _wait_exit_code(result)
    safe_id = strip_control(job_id)
    st = result.status
    wait_info: dict[str, Any] = {
        "outcome": result.outcome,
        "state": st.state.value if st else "unknown",
        "exitCode": st.exit_code if st else None,
        "timedOut": result.outcome == "timeout",
        "waitedSeconds": round(result.waited_seconds, 1),
    }
    failure = (
        failure_info(backend, st)
        if backend is not None and st is not None and result.outcome == "finished"
        else None
    )
    wait_info["failure"] = failure
    message: str | None = None
    if result.outcome == "timeout":
        message = (
            f"Stopped waiting for {job_id}: it is still running and billing. "
            f"`chasm job wait {job_id}` to keep waiting, `chasm job cancel {job_id}` to stop it."
        )
    elif result.outcome == "error":
        message = (
            f"Lost contact with the backend ({result.error}). {job_id}'s state is unknown "
            f"and it may still be running and billing: check `chasm job status {job_id}`."
        )
    elif result.outcome == "unknown-job":
        detail = st.detail if st and st.detail else "unknown job"
        message = f"{job_id}: {detail}"
    steps = {
        "finished": (
            (success_steps or [f"chasm job download {safe_id}"])
            if code == 0
            else [f"chasm job logs {safe_id}", "chasm job list"]
        ),
        "timeout": [f"chasm job wait {safe_id}", f"chasm job cancel {safe_id}"],
        "error": [f"chasm job status {safe_id}"],
        "unknown-job": ["chasm job list"],
    }[result.outcome]
    if json_mode:
        if launched is not None:
            data = {**launched, "wait": wait_info}
        else:
            base = _job_data(st) if st else {"jobId": safe_id, "state": "unknown"}
            data = {**base, "jobId": safe_id, **wait_info}
        emit_json(command, data, steps)
        if message:
            _ui.error(message)
        raise typer.Exit(code)
    if message:
        _ui.error(message)
    elif st:
        console.print(f"{safe_text(st.job_id)} finished: {_state(st)}", highlight=False)
        if failure:
            print_failure(failure, st.job_id, console)
        if code == 0:
            for step in success_steps or [f"chasm job download {job_id}"]:
                console.print(f"Next: {step}", markup=False, highlight=False)
    raise typer.Exit(code)


@app.command()
def wait(
    job_id: JobIdArg,
    timeout: WaitTimeoutOpt = None,
    poll_interval: PollIntervalOpt = 20.0,
    provider: ProviderOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Wait for a job to finish, then exit with its result.

    Exit code: 0 succeeded, 1 failed/cancelled or the wait timed out or lost contact (the job
    may still be running), 2 unknown job.
    """
    backend = get_backend(provider)
    result = _wait_for(
        backend,
        job_id,
        timeout_hours=timeout,
        poll_interval=poll_interval,
        json_mode=json_out,
    )
    _report_wait("job wait", job_id, result, json_out, backend=backend)


@app.command("list")
def list_jobs(provider: ProviderOpt = None, json_out: JsonOpt = False) -> None:
    """List jobs (newest first) with their state."""
    try:
        backend = get_backend(provider)
        jobs = [watchdog(backend, j) for j in backend.list_jobs()]
    except ComputeError as exc:
        raise fail(str(exc)) from exc
    if json_out:
        emit_json(
            "job list",
            {"jobs": [_job_data(j) for j in jobs]},
            [f"chasm job status {strip_control(jobs[0].job_id)}"] if jobs else [],
        )
        return
    table = Table(title="Jobs")
    for col in ("job id", "state", "started", "detail"):
        table.add_column(col)
    for j in jobs:
        started = f"{j.started_at:%Y-%m-%d %H:%M}" if j.started_at else "-"
        table.add_row(safe_text(j.job_id), _state(j), started, safe_text(j.detail or ""))
    console.print(table if jobs else "No jobs found.")


app.command("ls", hidden=True)(list_jobs)  # old name, kept so existing scripts keep working


@app.command()
def status(job_id: JobIdArg, provider: ProviderOpt = None, json_out: JsonOpt = False) -> None:
    """Show one job's state, exit code and (while running) hourly cost.

    Exit code: 0 pending/running/succeeded, 1 failed/cancelled, 2 unknown job or unreadable.
    """
    try:
        backend = get_backend(provider)
        s = watchdog(backend, backend.status(job_id))
    except ComputeError as exc:
        raise fail(str(exc)) from exc
    failure = failure_info(backend, s)
    if json_out:
        safe_id = strip_control(job_id)
        steps = {
            JobState.SUCCEEDED: [f"chasm job download {safe_id}"],
            JobState.PENDING: [f"chasm job logs {safe_id}", f"chasm job cancel {safe_id}"],
            JobState.RUNNING: [f"chasm job logs {safe_id}", f"chasm job cancel {safe_id}"],
            JobState.FAILED: [f"chasm job logs {safe_id}"],
            JobState.CANCELLED: ["chasm job list"],
            JobState.UNKNOWN: ["chasm job list"],
        }[s.state]
        emit_json("job status", {**_job_data(s), "failure": failure}, steps)
        if s.state is JobState.UNKNOWN:
            raise fail(f"{job_id}: {s.detail or 'unknown job'}", 2)
        if s.state in (JobState.FAILED, JobState.CANCELLED):
            raise typer.Exit(1)
        return
    if s.state is JobState.UNKNOWN:
        raise fail(f"{job_id}: {s.detail or 'unknown job'}", 2)
    console.print(f"{safe_text(s.job_id)}: {_state(s)}")
    for label, value in (
        ("exit code", s.exit_code),
        ("started", s.started_at),
        ("finished", s.finished_at),
        ("pod", safe_text(s.machine_id) if s.machine_id is not None else None),
        ("cost/hr", f"${s.hourly_cost:.2f}" if s.hourly_cost is not None else None),
        ("detail", safe_text(s.detail) if s.detail is not None else None),
    ):
        if value is not None:
            console.print(f"  {label}: {value}")
    if s.state is JobState.SUCCEEDED:
        console.print(f"Fetch results: chasm job download {job_id}", markup=False, highlight=False)
    if failure:
        print_failure(failure, s.job_id, console)
    if s.state in (JobState.FAILED, JobState.CANCELLED):
        raise typer.Exit(1)


@app.command()
def logs(
    job_id: JobIdArg,
    tail: Annotated[int, typer.Option("--tail", "-t", min=1, help="Last N lines.")] = 100,
    provider: ProviderOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Show the end of a job's log, read from the volume (works after the pod is gone)."""
    backend = get_backend(provider)
    try:
        text = backend.logs(job_id, tail=tail)
    except ComputeError as exc:
        raise fail(str(exc)) from exc
    try:  # a finished job must not leave its pod billing; never let this break the logs
        watchdog(backend, backend.status(job_id))
    except Exception as exc:  # best effort: whatever goes wrong here, the logs were already read
        log.debug("watchdog after logs skipped: %s", exc)
    if json_out:
        emit_json(
            "job logs",
            {"jobId": strip_control(job_id), "text": strip_control(text)},
            [f"chasm job status {strip_control(job_id)}"],
        )
        return
    if text:  # the pod wrote this: print as data, never as markup or terminal escapes
        console.print(
            printable(redact(strip_control(text))),
            markup=False,
            highlight=False,
            emoji=False,
            soft_wrap=True,
        )
    else:
        console.print("[dim](log is empty so far)[/dim]")


@app.command("download")
def download_artifacts(
    job_id: JobIdArg,
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            "-o",
            file_okay=False,
            help="Local destination folder (never inside the data folder).",
        ),
    ] = Path("remote_jobs"),
    provider: ProviderOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Download a job's artifacts, log and status from the volume into OUT/<job id>/."""
    guard_output("--out", out)
    backend = get_backend(provider)
    total = 0
    con = console_for(json_out, console)
    try:
        with con.status("Downloading...") as spinner:

            def on_progress(n: int) -> None:
                nonlocal total
                total += n
                spinner.update(f"Downloading... {human_size(total)}")

            paths = backend.pull(job_id, out, on_progress=on_progress)
    except (ComputeError, OSError) as exc:
        raise fail(str(exc)) from exc
    where = (out / job_id).resolve()
    if json_out:
        emit_json(
            "job download",
            {
                "jobId": strip_control(job_id),
                "outDir": str(where),
                "files": [str(p) for p in paths],
                "totalBytes": total,
            },
        )
        return
    con.print(
        f"[green]{len(paths)} file(s), {human_size(total)} -> {safe_text(str(where))}[/green]"
    )


app.command("pull", hidden=True)(download_artifacts)  # old name, kept for existing scripts


@app.command()
def cancel(
    job_id: JobIdArg,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask first.")] = False,
    provider: ProviderOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Terminate a job's pod now (stops billing). Files already on the volume are kept."""
    confirm_or_fail(f"Terminate the pod for {job_id}?", yes, json_mode=json_out)
    backend = get_backend(provider)
    audit = _audit()
    record_id: str | None = None
    try:
        record_id = audit.begin("job cancel", {"jobId": job_id})
    except AuditError as exc:  # unlike a launch, stopping spend is never blocked by the log
        warn(f"{exc}. Cancelling anyway.")
    try:
        backend.cancel(job_id)
    except ComputeError as exc:
        _finish_audit(audit, record_id, "failed", {"jobId": job_id, "error": str(exc)})
        raise fail(str(exc)) from exc
    _finish_audit(audit, record_id, "cancelled", {"jobId": job_id})
    if json_out:
        emit_json(
            "job cancel", {"jobId": strip_control(job_id), "cancelled": True}, ["chasm job list"]
        )
        return
    console.print(f"[green]Terminated {safe_text(job_id)}.[/green]")


def _reap_row(item: ReapItem) -> dict[str, Any]:
    return {
        "jobId": strip_control(item.job_id),
        "podId": strip_control(item.machine_id),
        "podStatus": strip_control(item.machine_status),
        "reason": strip_control(item.reason),
        "hourlyCost": item.hourly_cost,
    }


@app.command()
def reap(
    dry_run: Annotated[
        bool, typer.Option("--dry-run", "-n", help="List what would be stopped; stop nothing.")
    ] = False,
    provider: ProviderOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Stop pods that should not be running: their job finished, or ran past --max-hours.

    The "make sure nothing is billing" command. Only pods named like chasm jobs are touched, and
    only when the job's own status says it is over (or it is far past its time limit). Stopping
    a finished job's pod needs no confirmation; it is audited. Exit code 1 if a pod could not
    be stopped.
    """
    backend = get_backend(provider)
    if not isinstance(backend, Reaper):
        raise fail(f"Provider {backend.name!r} can't reap machines.")
    try:
        plan = backend.reap_plan()
    except ComputeError as exc:
        raise fail(str(exc)) from exc
    rows = [_reap_row(i) for i in plan]
    stopped: list[str] = []
    errors: list[str] = []
    if plan and not dry_run:
        audit = _audit()
        record_id: str | None = None
        try:
            record_id = audit.begin("job reap", {"pods": [r["podId"] for r in rows]})
        except AuditError as exc:
            warn(f"{exc}. Stopping the pods anyway.")
        for item in plan:
            try:
                backend.terminate_machine(item.machine_id)
                stopped.append(item.machine_id)
            except ComputeError as exc:
                errors.append(f"{item.machine_id}: {exc}")
        _finish_audit(
            audit,
            record_id,
            "cancelled" if stopped else "failed",
            {"stopped": stopped, "errors": errors},
        )
    if json_out:
        emit_json(
            "job reap",
            {"dryRun": dry_run, "pods": rows, "stopped": stopped, "errors": errors},
            ["chasm job list"],
        )
    elif not plan:
        console.print("[green]Nothing to stop: no pod of a finished or overdue job.[/green]")
    else:
        verb = "Would stop" if dry_run else "Stopped"
        for item in plan:
            done = dry_run or item.machine_id in stopped
            mark = verb if done else "[red]FAILED to stop[/red]"
            console.print(
                f"{mark} pod {safe_text(item.machine_id)} of {safe_text(item.job_id)}: "
                f"{safe_text(item.reason)}",
                highlight=False,
            )
        for err in errors:
            _ui.error(err)
    if errors:
        raise typer.Exit(1)
