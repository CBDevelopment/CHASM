"""Tests for `RunpodBackend`, `merge_status`, `expand_placeholders` and `RunpodApi.gpu_offers`.

The backend is exercised with small fake api/store objects (duck-typed, no network); the
catalog call goes through respx.
"""

import re
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
import respx

pytest.importorskip("boto3")  # backend.py imports the S3 volume reader

from chasm.compute import ComputeError, JobSpec, JobState, JobStatus, VolumeRef
from chasm.compute.runpod import api as runpod_api
from chasm.compute.runpod.api import GpuOffer, PodInfo, RunpodApi
from chasm.compute.runpod.backend import (
    DEFAULT_ENV,
    RunpodBackend,
    expand_placeholders,
    merge_status,
)
from chasm.compute.runpod.config import RunpodConfig
from chasm.compute.runpod.volume import VolumeStore

JOB = "20261209-0142-sam-a1b2c3"
OTHER = "20261208-2359-train-ffffff"
VOLUME = VolumeRef(id="vol123", datacenter="EU-RO-1")
CONFIG = RunpodConfig(volume_id="vol123", datacenter="EU-RO-1", image="cfg/image:1")
SPEC = JobSpec(
    name="sam",
    command=("chasm", "sam", "process-swpc", "/workspace/data", "-o", "{output}"),
    gpu_types=("NVIDIA A40",),
    volume=VOLUME,
)


def spec_with(**changes: Any) -> JobSpec:
    fields: dict[str, Any] = {
        "name": SPEC.name,
        "command": SPEC.command,
        "gpu_types": SPEC.gpu_types,
        "volume": SPEC.volume,
    }
    fields.update(changes)
    return JobSpec(**fields)


def pod(name: str = JOB, status: str = "RUNNING", *, queued: bool = False) -> PodInfo:
    return PodInfo(id="pod1", name=name, status=status, cost=0.59, queued=queued)


def vol_status(state: JobState, job_id: str = JOB, **extra: Any) -> JobStatus:
    return JobStatus(
        job_id=job_id,
        state=state,
        started_at=datetime(2026, 12, 9, 1, 43, tzinfo=UTC),
        **extra,
    )


# ---- fakes ------------------------------------------------------------------------------


class FakeApi:
    def __init__(self) -> None:
        self.pods: list[PodInfo] = []
        self.created: list[tuple[JobSpec, str, list[str], bool]] = []
        self.terminated: list[str] = []
        self.find_calls: list[str] = []

    def create_pod(
        self, spec: JobSpec, job_id: str, command: list[str], *, queue: bool = False
    ) -> PodInfo:
        self.created.append((spec, job_id, list(command), queue))
        return PodInfo(id="pod1", name=job_id, status="PROVISIONING", cost=0.59)

    def find_pod(self, job_id: str) -> PodInfo | None:
        self.find_calls.append(job_id)
        return next((p for p in self.pods if p.name == job_id), None)

    def list_pods(self, name_prefix: str | None = None) -> list[PodInfo]:
        return list(self.pods)

    def terminate_pod(self, pod_id: str) -> bool:
        self.terminated.append(pod_id)
        return True


class FakeStore:
    def __init__(self) -> None:
        self.statuses: dict[str, JobStatus] = {}
        self.ids: list[str] = []
        self.logs: dict[str, str] = {}
        self.pulled: list[tuple[str, Path]] = []

    def read_status(self, job_id: str) -> JobStatus | None:
        return self.statuses.get(job_id)

    def list_job_ids(self) -> list[str]:
        return list(self.ids)

    def read_log(self, job_id: str, tail: int | None = None) -> str:
        text = self.logs.get(job_id, "")
        return "\n".join(text.splitlines()[-tail:]) if tail else text

    def download_job(
        self, job_id: str, dest: Path, on_progress: Callable[[int], None] | None = None
    ) -> list[Path]:
        self.pulled.append((job_id, dest))
        if on_progress:
            on_progress(123)
        return [dest / job_id / "status.json"]


def make_backend(
    api: FakeApi | None = None, store: FakeStore | None = None
) -> tuple[RunpodBackend, FakeApi, FakeStore | None]:
    api = api or FakeApi()
    backend = RunpodBackend(cast(RunpodApi, api), CONFIG, cast(VolumeStore | None, store))
    return backend, api, store


# ---- expand_placeholders ----------------------------------------------------------------


def test_expand_placeholders_fills_paths() -> None:
    command = ("run", "--out={output}", "{job_dir}/x", "{mount}/data", "plain")
    assert expand_placeholders(command, SPEC, JOB) == (
        "run",
        f"--out=/workspace/jobs/{JOB}/outputs",
        f"/workspace/jobs/{JOB}/x",
        "/workspace/data",
        "plain",
    )


def test_expand_placeholders_leaves_other_text_alone() -> None:
    command = ("echo", "{unknown}", "{}", "$HOME", "{output")
    assert expand_placeholders(command, SPEC, JOB) == command


def test_expand_placeholders_respects_mount_path() -> None:
    spec = spec_with(volume=VolumeRef(id="v", datacenter="EU-RO-1", mount_path="/vol/"))
    assert expand_placeholders(("{mount}", "{output}"), spec, JOB) == (
        "/vol",
        f"/vol/jobs/{JOB}/outputs",
    )


# ---- merge_status -----------------------------------------------------------------------


@pytest.mark.parametrize("final", [JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED])
def test_merge_finished_volume_status_wins(final: JobState) -> None:
    merged = merge_status(JOB, vol_status(final, exit_code=0), pod(status="RUNNING"))
    assert merged.state is final
    assert merged.exit_code == 0
    assert merged.machine_id == "pod1"
    assert merged.hourly_cost is None  # finished: no longer accruing


def test_merge_pod_gone_while_volume_says_running_is_failed() -> None:
    merged = merge_status(JOB, vol_status(JobState.RUNNING), None)
    assert merged.state is JobState.FAILED
    assert merged.detail is not None
    assert "pod no longer exists" in merged.detail
    assert merged.started_at is not None


@pytest.mark.parametrize("pod_status", ["EXITED", "ERROR", "TERMINATED"])
def test_merge_pod_finished_without_report_is_failed_when_volume_readable(
    pod_status: str,
) -> None:
    merged = merge_status(JOB, None, pod(status=pod_status))
    assert merged.state is JobState.FAILED
    assert merged.detail is not None
    assert pod_status in merged.detail


def test_merge_pod_exited_with_running_volume_status_is_failed() -> None:
    merged = merge_status(JOB, vol_status(JobState.RUNNING), pod(status="EXITED"))
    assert merged.state is JobState.FAILED


def test_merge_pod_exited_without_s3_keys_is_unknown() -> None:
    merged = merge_status(JOB, None, pod(status="EXITED"), can_read_volume=False)
    assert merged.state is JobState.UNKNOWN
    assert merged.detail is not None
    assert "S3" in merged.detail


@pytest.mark.parametrize("pod_status", ["PROVISIONING", "STARTING"])
def test_merge_starting_pod_is_pending(pod_status: str) -> None:
    assert merge_status(JOB, None, pod(status=pod_status)).state is JobState.PENDING


def test_merge_queued_pod_is_pending() -> None:
    assert merge_status(JOB, None, pod(status="QUEUED", queued=True)).state is JobState.PENDING


def test_merge_running_pod_without_report_is_running() -> None:
    assert merge_status(JOB, None, pod(status="RUNNING")).state is JobState.RUNNING


def test_merge_running_pod_with_running_report_is_running() -> None:
    merged = merge_status(JOB, vol_status(JobState.RUNNING), pod(status="RUNNING"))
    assert merged.state is JobState.RUNNING
    assert merged.started_at is not None


def test_merge_carries_cost_and_machine_id_while_active() -> None:
    merged = merge_status(JOB, None, pod(status="RUNNING"))
    assert merged.machine_id == "pod1"
    assert merged.hourly_cost == 0.59
    assert merged.job_id == JOB


def test_merge_no_pod_no_volume_is_unknown() -> None:
    merged = merge_status(JOB, None, None)
    assert merged.state is JobState.UNKNOWN
    assert merged.detail == "no such job"
    assert merged.machine_id is None


def test_merge_no_pod_no_s3_keys_hints_at_keys() -> None:
    merged = merge_status(JOB, None, None, can_read_volume=False)
    assert merged.state is JobState.UNKNOWN
    assert merged.detail is not None
    assert "S3" in merged.detail


# ---- launch -----------------------------------------------------------------------------


def test_launch_fills_image_from_config_and_expands_command() -> None:
    backend, api, _ = make_backend()
    job_id, created = backend.launch(SPEC)

    spec, sent_id, command, queue = api.created[0]
    assert sent_id == job_id
    assert created.id == "pod1"
    assert spec.image == "cfg/image:1"
    assert queue is False
    assert command[:2] == ["bash", "-c"]
    assert len(command) == 3
    script = command[2]
    assert f"/workspace/jobs/{job_id}/outputs" in script
    assert "{output}" not in script
    assert spec.command[-1] == f"/workspace/jobs/{job_id}/outputs"


def test_launch_keeps_explicit_image() -> None:
    backend, api, _ = make_backend()
    backend.launch(spec_with(image="mine/image:9"))
    assert api.created[0][0].image == "mine/image:9"


def test_launch_merges_default_env_under_user_env() -> None:
    backend, api, _ = make_backend()
    backend.launch(spec_with(env={"A": "1"}))
    assert api.created[0][0].env == {**DEFAULT_ENV, "A": "1"}
    assert DEFAULT_ENV["PIP_BREAK_SYSTEM_PACKAGES"] == "1"

    backend.launch(spec_with(env={"PIP_BREAK_SYSTEM_PACKAGES": "0"}))
    assert api.created[1][0].env["PIP_BREAK_SYSTEM_PACKAGES"] == "0"


def test_launch_passes_queue_flag() -> None:
    backend, api, _ = make_backend()
    backend.launch(SPEC, queue=True)
    assert api.created[0][3] is True


def test_submit_returns_job_id_in_expected_format() -> None:
    backend, api, _ = make_backend()
    job_id = backend.submit(SPEC)
    assert re.fullmatch(r"\d{8}-\d{4}-sam-[0-9a-f]{6}", job_id)
    assert api.created[0][1] == job_id


def test_launch_job_ids_are_unique() -> None:
    backend, _, _ = make_backend()
    assert backend.submit(SPEC) != backend.submit(SPEC)


# ---- status -----------------------------------------------------------------------------


def test_status_still_looks_for_the_pod_when_volume_already_finished() -> None:
    store = FakeStore()
    store.statuses[JOB] = vol_status(JobState.SUCCEEDED, exit_code=0)
    backend, api, _ = make_backend(store=store)

    assert backend.status(JOB).state is JobState.SUCCEEDED
    assert api.find_calls == [JOB]  # a finished job's pod may still be alive and billing


def test_status_looks_up_pod_while_volume_not_finished() -> None:
    store = FakeStore()
    store.statuses[JOB] = vol_status(JobState.RUNNING)
    api = FakeApi()
    api.pods = [pod()]
    backend, _, _ = make_backend(api, store)

    status = backend.status(JOB)
    assert api.find_calls == [JOB]
    assert status.state is JobState.RUNNING
    assert status.hourly_cost == 0.59


def test_status_without_store_uses_pod_only() -> None:
    api = FakeApi()
    api.pods = [pod(status="EXITED")]
    backend, _, _ = make_backend(api)
    status = backend.status(JOB)
    assert status.state is JobState.UNKNOWN
    assert status.detail is not None
    assert "S3" in status.detail


# ---- list_jobs --------------------------------------------------------------------------


def test_list_jobs_unions_volume_ids_and_ignores_foreign_pods() -> None:
    api = FakeApi()
    api.pods = [pod(JOB, "RUNNING"), pod("my-dev-box", "RUNNING")]
    store = FakeStore()
    store.ids = [OTHER]
    store.statuses[OTHER] = vol_status(JobState.SUCCEEDED, OTHER, exit_code=0)
    backend, _, _ = make_backend(api, store)

    jobs = backend.list_jobs()
    assert [j.job_id for j in jobs] == [JOB, OTHER]  # newest first
    assert {j.job_id: j.state for j in jobs} == {
        JOB: JobState.RUNNING,
        OTHER: JobState.SUCCEEDED,
    }
    assert all(j.job_id != "my-dev-box" for j in jobs)


def test_list_jobs_without_store_only_lists_job_pods() -> None:
    api = FakeApi()
    api.pods = [pod(JOB, "STARTING"), pod("something-else", "RUNNING")]
    backend, _, _ = make_backend(api)
    jobs = backend.list_jobs()
    assert [j.job_id for j in jobs] == [JOB]
    assert jobs[0].state is JobState.PENDING


def test_list_jobs_empty() -> None:
    backend, _, _ = make_backend(store=FakeStore())
    assert backend.list_jobs() == []


# ---- cancel / logs / pull ---------------------------------------------------------------


def test_cancel_terminates_the_jobs_pod() -> None:
    api = FakeApi()
    api.pods = [pod()]
    backend, _, _ = make_backend(api)
    backend.cancel(JOB)
    assert api.terminated == ["pod1"]


def test_cancel_without_pod_raises() -> None:
    backend, api, _ = make_backend()
    with pytest.raises(ComputeError, match="No running pod"):
        backend.cancel(JOB)
    assert api.terminated == []


def test_logs_and_pull_without_store_name_the_s3_env_vars() -> None:
    backend, _, _ = make_backend()
    with pytest.raises(ComputeError, match="CHASM_RUNPOD_S3_ACCESS_KEY"):
        backend.logs(JOB)
    with pytest.raises(ComputeError, match="CHASM_RUNPOD_S3_SECRET_KEY"):
        backend.pull(JOB, Path("out"))


def test_logs_reads_from_store_with_tail() -> None:
    store = FakeStore()
    store.logs[JOB] = "a\nb\nc\nd"
    backend, _, _ = make_backend(store=store)
    assert backend.logs(JOB, tail=2) == "c\nd"
    assert backend.logs(JOB) == "a\nb\nc\nd"


def test_pull_delegates_to_store_with_progress(tmp_path: Path) -> None:
    store = FakeStore()
    backend, _, _ = make_backend(store=store)
    seen: list[int] = []
    paths = backend.pull(JOB, tmp_path, on_progress=seen.append)
    assert store.pulled == [(JOB, tmp_path)]
    assert paths == [tmp_path / JOB / "status.json"]
    assert seen == [123]


def test_gpu_offers_property_and_config_exposed() -> None:
    backend, _, _ = make_backend()
    assert backend.config is CONFIG
    assert backend.name == "runpod"


# ---- RunpodApi.gpu_offers ---------------------------------------------------------------

CATALOG = f"{runpod_api.API_BASE}/catalog/gpus"


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as r:
        yield r


def gpu(gpu_id: str, price: dict[str, float] | None, **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"id": gpu_id, "name": gpu_id.split()[-1], "memory": 24, **extra}
    if price is not None:
        body["price"] = price
    return body


def test_gpu_offers_with_availability_sends_expected_query(router: respx.MockRouter) -> None:
    route = router.get(CATALOG).respond(json={"gpus": []})
    with RunpodApi("key") as api:
        api.gpu_offers(cloud="COMMUNITY", count=2)

    params = dict(route.calls[0].request.url.params)
    assert params == {
        "include": "AVAILABILITY",
        "product": "POD",
        "cloud": "COMMUNITY",
        "count": "2",
    }


def test_gpu_offers_default_availability_query_is_secure_single(
    router: respx.MockRouter,
) -> None:
    route = router.get(CATALOG).respond(json={"gpus": []})
    with RunpodApi("key") as api:
        api.gpu_offers()
    params = dict(route.calls[0].request.url.params)
    assert params["cloud"] == "SECURE"
    assert params["count"] == "1"


def test_gpu_offers_without_availability_sends_no_params(router: respx.MockRouter) -> None:
    route = router.get(CATALOG).respond(json={"gpus": []})
    with RunpodApi("key") as api:
        api.gpu_offers(cloud="COMMUNITY", count=4, availability=False)
    assert dict(route.calls[0].request.url.params) == {}


def test_gpu_offers_sorted_cheapest_first_with_missing_prices_last(
    router: respx.MockRouter,
) -> None:
    router.get(CATALOG).respond(
        json={
            "gpus": [
                gpu("NVIDIA Pricey", {"secure": 2.39}),
                gpu("NVIDIA Zeta", None),
                gpu("NVIDIA Cheap", {"secure": 0.35}),
                gpu("NVIDIA CommunityOnly", {"community": 0.2}),
                gpu("NVIDIA Alpha", None),
                gpu("NVIDIA Mid", {"secure": 0.59}),
            ]
        }
    )
    with RunpodApi("key") as api:
        offers = api.gpu_offers(availability=False)

    assert [o.id for o in offers] == [
        "NVIDIA Cheap",
        "NVIDIA Mid",
        "NVIDIA Pricey",
        "NVIDIA Alpha",  # no price: last, ties by id
        "NVIDIA CommunityOnly",  # no *secure* price
        "NVIDIA Zeta",
    ]
    assert [o.price for o in offers[:3]] == [0.35, 0.59, 2.39]
    assert all(o.price is None for o in offers[3:])


def test_gpu_offers_picks_price_by_cloud(router: respx.MockRouter) -> None:
    router.get(CATALOG).respond(
        json={"gpus": [gpu("NVIDIA A40", {"secure": 0.59, "community": 0.35, "serverless": 1.22})]}
    )
    with RunpodApi("key") as api:
        secure = api.gpu_offers(cloud="SECURE", availability=False)
        community = api.gpu_offers(cloud="COMMUNITY", availability=False)
    assert secure[0].price == 0.59
    assert community[0].price == 0.35


def test_gpu_offers_maps_availability_and_datacenters(router: respx.MockRouter) -> None:
    router.get(CATALOG).respond(
        json={
            "gpus": [
                gpu(
                    "NVIDIA A40",
                    {"secure": 0.59},
                    availability="LOW",
                    dataCenters=[
                        {"id": "CA-MTL-1", "name": "CA-MTL-1", "availability": "LOW"},
                        {"id": "EU-SE-1", "name": "EU-SE-1", "availability": "HIGH"},
                    ],
                )
            ]
        }
    )
    with RunpodApi("key") as api:
        (offer,) = api.gpu_offers()
    assert offer == GpuOffer(
        id="NVIDIA A40",
        name="A40",
        memory_gb=24,
        price=0.59,
        availability="LOW",
        datacenters={"CA-MTL-1": "LOW", "EU-SE-1": "HIGH"},
    )


def test_gpu_offers_error_status_raises_compute_error(router: respx.MockRouter) -> None:
    router.get(CATALOG).respond(
        400,
        json={"title": "bad", "status": 400, "detail": "product is required"},
        headers={"content-type": "application/problem+json"},
    )
    with RunpodApi("key") as api, pytest.raises(ComputeError):
        api.gpu_offers()


# ---- upload (delegates to the volume store) ----------------------------------------------


class UploadStore(FakeStore):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, ...]] = []

    def upload_file(self, local: Path, key: str, **kw: object) -> str:
        self.calls.append(("file", str(local), key, str(kw.get("force"))))
        return "uploaded"

    def upload_dir(self, local_dir: Path, prefix: str, **kw: object) -> Any:
        self.calls.append(("dir", str(local_dir), prefix, str(kw.get("force"))))
        return "result"

    def exists(self, key: str) -> bool:
        return key == "wheels/x.whl"


def test_backend_upload_delegates_to_the_store() -> None:
    store = UploadStore()
    backend, _, _ = make_backend(store=store)
    assert backend.upload_file(Path("a"), "k/a", force=True) == "uploaded"
    assert cast(Any, backend.upload_dir(Path("d"), "k")) == "result"
    assert backend.object_exists("wheels/x.whl") and not backend.object_exists("nope")
    assert store.calls == [("file", "a", "k/a", "True"), ("dir", "d", "k", "False")]


def test_backend_upload_without_s3_keys_explains() -> None:
    backend, _, _ = make_backend()
    with pytest.raises(ComputeError, match="upload files without S3 keys"):
        backend.upload_file(Path("a"), "k/a")
    with pytest.raises(ComputeError, match="S3 keys"):
        backend.upload_dir(Path("d"), "k")
