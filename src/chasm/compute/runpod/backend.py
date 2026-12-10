"""Runpod implementation of `ComputeBackend`.

A job is one pod whose main command is the rendered bootstrap script (see `bootstrap.py`).
Truth about a job comes from two places and `merge_status` reconciles them:
  * `status.json` on the network volume, written by the script (needs the S3 keys to read), and
  * the pod itself (Pod API), which still tells us when the script never got to report.
"""

import dataclasses
import logging
import re
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

from chasm.compute.base import ComputeError, JobState, JobStatus, ProgressCallback, ReapItem
from chasm.compute.jobs import job_key, new_job_id
from chasm.compute.runpod.api import GpuOffer, PodInfo, RunpodApi
from chasm.compute.runpod.bootstrap import render_bootstrap
from chasm.compute.runpod.config import RunpodConfig
from chasm.compute.runpod.volume import UploadResult, VolumeStore
from chasm.compute.spec import JobSpec

log = logging.getLogger(__name__)

# Official PyTorch images keep torch in the system Python (PEP 668); let `pip install` proceed.
DEFAULT_ENV = {"PIP_BREAK_SYSTEM_PACKAGES": "1"}
_JOB_ID = re.compile(r"^\d{8}-\d{4}-")
_STARTING = {"PROVISIONING", "STARTING", "QUEUED"}
# The pod's own `timeout` fires at max_hours (+30 s kill); past this much more it is stuck.
OVERDUE_GRACE = timedelta(minutes=10)


def overdue(status: JobStatus, now: datetime | None = None) -> bool:
    """A job that says it is running, has a time limit, and is well past it."""
    if status.state.finished or status.started_at is None or status.max_hours is None:
        return False
    started = status.started_at
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    return (now or datetime.now(UTC)) > started + timedelta(hours=status.max_hours) + OVERDUE_GRACE


def expand_placeholders(command: tuple[str, ...], spec: JobSpec, job_id: str) -> tuple[str, ...]:
    """Fill `{output}`, `{job_dir}` and `{mount}` in argv with this job's remote paths."""
    mount = spec.volume.mount_path.rstrip("/")
    values = {
        "mount": mount,
        "job_dir": f"{mount}/{job_key(job_id)}",
        "output": f"{mount}/{job_key(job_id, 'outputs')}",
    }
    pattern = re.compile(r"\{(mount|job_dir|output)\}")
    return tuple(pattern.sub(lambda m: values[m[1]], arg) for arg in command)


def merge_status(
    job_id: str, volume: JobStatus | None, pod: PodInfo | None, *, can_read_volume: bool = True
) -> JobStatus:
    """Combine the job's own report with what the pod says. Pure, so it is easy to test."""
    cost = pod.cost if pod else None
    machine = pod.id if pod else None
    if volume is not None and volume.state.finished:
        return dataclasses.replace(volume, machine_id=machine, hourly_cost=None)

    def make(state: JobState, detail: str | None) -> JobStatus:
        return JobStatus(
            job_id,
            state,
            started_at=volume.started_at if volume else None,
            max_hours=volume.max_hours if volume else None,
            machine_id=machine,
            hourly_cost=cost,
            detail=detail,
        )

    if pod is None:
        if volume is not None:  # said "running" but the pod is gone: cancelled or killed
            return make(JobState.FAILED, "pod no longer exists; the job did not finish")
        detail = None if can_read_volume else "pod gone; set S3 keys to read the result"
        return make(JobState.UNKNOWN, detail or "no such job")
    if pod.finished:
        if volume is None and not can_read_volume:
            return make(JobState.UNKNOWN, f"pod {pod.status}; set S3 keys to read the result")
        return make(JobState.FAILED, f"pod {pod.status} before the job reported a result")
    if volume is None:
        starting = pod.queued or pod.status in _STARTING
        return make(JobState.PENDING if starting else JobState.RUNNING, None)
    return make(JobState.RUNNING, None)


def _flag_overdue(status: JobStatus) -> JobStatus:
    if overdue(status):
        return dataclasses.replace(
            status, detail="running past its --max-hours: `chasm job reap` stops it"
        )
    return status


class RunpodBackend:
    name = "runpod"

    def __init__(
        self, api: RunpodApi, config: RunpodConfig, store: VolumeStore | None = None
    ) -> None:
        self._api = api
        self._config = config
        self._store = store

    # ---- helpers ------------------------------------------------------------------------

    def _need_store(self, action: str) -> VolumeStore:
        if self._store is None:
            raise ComputeError(
                f"Can't {action} without S3 keys. Set CHASM_RUNPOD_S3_ACCESS_KEY and "
                "CHASM_RUNPOD_S3_SECRET_KEY (Runpod console > Credentials > S3 API keys)."
            )
        return self._store

    def gpu_offers(
        self, *, cloud: str = "SECURE", count: int = 1, availability: bool = True
    ) -> list[GpuOffer]:
        return self._api.gpu_offers(cloud=cloud, count=count, availability=availability)

    @property
    def config(self) -> RunpodConfig:
        return self._config

    # ---- ComputeBackend -----------------------------------------------------------------

    def launch(self, spec: JobSpec, *, queue: bool = False) -> tuple[str, PodInfo]:
        """Submit and also return the created pod (for its hourly price)."""
        job_id = spec.job_id or new_job_id(spec.name)
        spec = dataclasses.replace(
            spec,
            image=spec.image or self._config.image,
            env={**DEFAULT_ENV, **spec.env},
            command=expand_placeholders(spec.command, spec, job_id),
        )
        script = render_bootstrap(spec, job_id)
        pod = self._api.create_pod(spec, job_id, ["bash", "-c", script], queue=queue)
        log.info("job %s -> pod %s", job_id, pod.id)
        return job_id, pod

    def submit(self, spec: JobSpec) -> str:
        return self.launch(spec)[0]

    def status(self, job_id: str) -> JobStatus:
        volume = self._store.read_status(job_id) if self._store else None
        # Always look for the pod: a finished job whose pod is still alive keeps billing, and the
        # caller (the watchdog in `chasm job`) needs to know so it can terminate it.
        pod = self._api.find_pod(job_id)
        return _flag_overdue(
            merge_status(job_id, volume, pod, can_read_volume=self._store is not None)
        )

    def logs(self, job_id: str, *, tail: int | None = None) -> str:
        return self._need_store("read logs").read_log(job_id, tail=tail)

    def cancel(self, job_id: str) -> None:
        pod = self._api.find_pod(job_id)
        if pod is None:
            raise ComputeError(f"No running pod for {job_id}; it has finished or is already gone")
        self._api.terminate_pod(pod.id)

    def terminate_machine(self, pod_id: str) -> bool:
        """Delete a pod by id (True if it existed). The watchdog and `reap` use this."""
        return self._api.terminate_pod(pod_id)

    def reap_plan(self, now: datetime | None = None) -> list[ReapItem]:
        """Pods of chasm jobs that should not be running: finished job, or past its limit.

        Only pods named like job ids are considered. Reads each job's status.json, so it needs
        the S3 keys; pods whose job it cannot read are left alone.
        """
        store = self._need_store("check which jobs finished")
        items: list[ReapItem] = []
        for pod in self._api.list_pods():
            if not _JOB_ID.match(pod.name):
                continue
            volume = store.read_status(pod.name)
            if volume is not None and volume.state.finished:
                reason = f"job {volume.state.value} but its pod is still {pod.status}"
            elif volume is not None and overdue(volume, now):
                reason = f"running past its {volume.max_hours:g} h limit"
            elif pod.finished:
                reason = f"pod is {pod.status}"
            else:
                continue
            items.append(ReapItem(pod.name, pod.id, pod.status, reason, pod.cost))
        return items

    def list_jobs(self) -> list[JobStatus]:
        pods: Mapping[str, PodInfo] = {
            p.name: p for p in self._api.list_pods() if _JOB_ID.match(p.name)
        }
        ids = set(pods)
        if self._store:
            ids.update(self._store.list_job_ids())
        out: list[JobStatus] = []
        for job_id in sorted(ids, reverse=True):
            volume = self._store.read_status(job_id) if self._store else None
            out.append(
                _flag_overdue(
                    merge_status(
                        job_id, volume, pods.get(job_id), can_read_volume=bool(self._store)
                    )
                )
            )
        return out

    def pull(
        self, job_id: str, dest: Path, *, on_progress: ProgressCallback | None = None
    ) -> list[Path]:
        return self._need_store("pull artifacts").download_job(
            job_id, dest, on_progress=on_progress
        )

    def upload_file(
        self,
        local: Path,
        key: str,
        *,
        force: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> str:
        """Copy one local file to `key` on the volume. Returns "uploaded" or "skipped"."""
        return self._need_store("upload files").upload_file(
            local, key, force=force, on_progress=on_progress
        )

    def upload_dir(
        self,
        local_dir: Path,
        prefix: str,
        *,
        include: Callable[[Path], bool] | None = None,
        force: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> UploadResult:
        """Copy a folder to `prefix/` on the volume, skipping files already there unchanged."""
        return self._need_store("upload files").upload_dir(
            local_dir, prefix, include=include, force=force, on_progress=on_progress
        )

    def object_exists(self, key: str) -> bool:
        return self._need_store("check the volume").exists(key)

    def volume_objects(self) -> dict[str, int]:
        """Every file on the volume (key -> bytes): read-only, one paginated S3 listing."""
        return self._need_store("list the volume").list_objects()

    def volume_capacity_gb(self) -> int | None:
        """The volume's size from the Runpod API (None if it is not in the account's list)."""
        for volume in self._api.list_volumes():
            if volume.id == self._config.volume_id:
                return volume.size_gb
        return None


def make_backend(config: RunpodConfig | None = None) -> RunpodBackend:
    """Build a backend from the environment (API key, volume, optional S3 keys)."""
    from chasm.compute.runpod import volume
    from chasm.compute.runpod.api import make_client
    from chasm.compute.runpod.config import load_api_key

    config = config or RunpodConfig.from_env()
    api = RunpodApi(load_api_key(), client=make_client())
    store = None
    if config.s3_access_key and config.s3_secret_key:
        config.require_s3_datacenter()  # keys given but the volume can't be reached over S3
        client = volume.make_s3_client(
            config.datacenter, config.s3_access_key, config.s3_secret_key
        )
        store = VolumeStore(client, config.volume_id)
    return RunpodBackend(api, config, store)
