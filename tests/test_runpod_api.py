import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from chasm.compute import ComputeError, JobSpec, VolumeRef
from chasm.compute.runpod import api as runpod_api
from chasm.compute.runpod import config
from chasm.compute.runpod.api import PodInfo, RunpodApi, RunpodApiError

KEY = "rpa_SECRET_do_not_leak_123"
BASE = runpod_api.API_BASE
PODS = f"{BASE}/pods"
VOLUME = VolumeRef(id="vol123", datacenter="EU-RO-1")
SPEC = JobSpec(
    name="sam",
    command=("chasm", "sam", "process-swpc"),
    gpu_types=("NVIDIA GeForce RTX 4090", "NVIDIA RTX A5000"),
    volume=VOLUME,
    env={"CHASM_X": "1"},
)
JOB = "20261209-0142-sam-a1b2c3"
COMMAND = ["bash", "-lc", "echo hi"]

# Every top-level key the CreatePodRequest schema allows (checked against the OpenAPI spec).
ALLOWED_CREATE_KEYS = {
    "args", "cmd", "entrypoint", "disk", "env", "image", "ports", "registry", "name", "cloud",
    "cpu", "dataCenterIds", "globalNetworking", "gpu", "mounts", "startJupyter", "startSsh",
    "templateId", "queue",
}  # fmt: skip


def pod_json(pod_id: str = "pod1", name: str = JOB, status: str = "PROVISIONING") -> dict[str, Any]:
    return {
        "id": pod_id,
        "name": name,
        "status": status,
        "cost": 0.69,
        "gpu": {"id": "NVIDIA GeForce RTX 4090", "count": 1, "vcpuCount": 8, "memory": 32},
        "createdAt": "2026-12-09T01:42:00Z",
        "startedAt": None,
    }


def problem(status: int, detail: str, **extra: Any) -> httpx.Response:
    body = {"title": "err", "status": status, "detail": detail, **extra}
    return httpx.Response(status, json=body, headers={"content-type": "application/problem+json"})


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as r:
        yield r


@pytest.fixture
def sleeps() -> list[float]:
    return []


@pytest.fixture
def client(sleeps: list[float]) -> Iterator[RunpodApi]:
    with RunpodApi(KEY, sleep=sleeps.append) as c:
        yield c


def sent(route: respx.Route, n: int = 0) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(route.calls[n].request.content)
    return body


# ---- create ---------------------------------------------------------------------------


def test_create_payload_matches_spec(router: respx.MockRouter, client: RunpodApi) -> None:
    route = router.post(PODS).respond(201, json=pod_json())
    pod = client.create_pod(SPEC, JOB, COMMAND)

    assert sent(route) == {
        "name": JOB,
        "image": config.DEFAULT_IMAGE,
        "entrypoint": ["bash"],
        "cmd": ["-lc", "echo hi"],
        "env": {"CHASM_X": "1"},
        "disk": 50,
        "cloud": "SECURE",
        "gpu": {"id": "NVIDIA GeForce RTX 4090", "count": 1},
        "dataCenterIds": ["EU-RO-1"],
        "mounts": {"network": [{"volumeId": "vol123", "path": "/workspace"}]},
    }
    assert set(sent(route)) <= ALLOWED_CREATE_KEYS
    assert "ports" not in sent(route)
    assert "queue" not in sent(route)
    assert pod == PodInfo(
        id="pod1",
        name=JOB,
        status="PROVISIONING",
        cost=0.69,
        gpu="NVIDIA GeForce RTX 4090 x1",
        created_at=pod.created_at,
        started_at=None,
    )
    assert pod.created_at is not None
    assert not pod.queued
    assert not pod.finished


def test_create_sends_bearer_key_per_request(router: respx.MockRouter, client: RunpodApi) -> None:
    route = router.post(PODS).respond(201, json=pod_json())
    client.create_pod(SPEC, JOB, COMMAND)
    assert route.calls[0].request.headers["authorization"] == f"Bearer {KEY}"


def test_create_uses_spec_image_and_custom_default(router: respx.MockRouter) -> None:
    route = router.post(PODS).respond(201, json=pod_json())
    with RunpodApi(KEY, default_image="my/image:1") as c:
        c.create_pod(SPEC, JOB, COMMAND)
        c.create_pod(
            JobSpec(
                name="x",
                command=("a",),
                gpu_types=("g",),
                volume=VOLUME,
                image="spec/image:2",
                gpu_count=2,
                cloud="COMMUNITY",
            ),
            JOB,
            ["a"],
        )
    assert sent(route, 0)["image"] == "my/image:1"
    second = sent(route, 1)
    assert second["image"] == "spec/image:2"
    assert second["gpu"] == {"id": "g", "count": 2}
    assert second["cloud"] == "COMMUNITY"
    assert second["entrypoint"] == ["a"]
    assert second["cmd"] == []


def test_create_202_queued_pod(router: respx.MockRouter, client: RunpodApi) -> None:
    route = router.post(PODS).respond(
        202, json={"id": "q1", "status": "QUEUED", "podId": None, "name": JOB}
    )
    pod = client.create_pod(SPEC, JOB, COMMAND, queue=True)
    assert sent(route)["queue"] == {}
    assert pod.queued
    assert pod.id == "q1"
    assert pod.status == "QUEUED"


def test_create_tries_next_gpu_on_400(router: respx.MockRouter, client: RunpodApi) -> None:
    route = router.post(PODS).mock(
        side_effect=[problem(400, "could not be placed"), httpx.Response(201, json=pod_json("p2"))]
    )
    pod = client.create_pod(SPEC, JOB, COMMAND)
    assert pod.id == "p2"
    assert [sent(route, i)["gpu"]["id"] for i in range(2)] == list(SPEC.gpu_types)


def test_create_all_gpus_unavailable(router: respx.MockRouter, client: RunpodApi) -> None:
    router.post(PODS).mock(return_value=problem(400, "could not be placed"))
    with pytest.raises(RunpodApiError) as exc:
        client.create_pod(SPEC, JOB, COMMAND)
    assert exc.value.status == 400
    assert "EU-RO-1" in str(exc.value)
    assert "NVIDIA RTX A5000" in str(exc.value)
    assert len(router.calls) == 2


def test_create_422_not_retried_and_lists_errors(
    router: respx.MockRouter, client: RunpodApi
) -> None:
    router.post(PODS).mock(
        return_value=problem(422, "Request validation failed.", errors=["gpu.id: required"])
    )
    with pytest.raises(RunpodApiError) as exc:
        client.create_pod(SPEC, JOB, COMMAND)
    assert exc.value.status == 422
    assert "gpu.id: required" in str(exc.value)
    assert len(router.calls) == 1


def test_create_409_stops_loop(router: respx.MockRouter, client: RunpodApi) -> None:
    router.post(PODS).mock(return_value=problem(409, "usage tier limit on concurrent GPUs"))
    with pytest.raises(RunpodApiError, match="concurrent GPUs") as exc:
        client.create_pod(SPEC, JOB, COMMAND)
    assert exc.value.status == 409
    assert len(router.calls) == 1


def test_create_5xx_not_retried_and_points_at_find_pod(
    router: respx.MockRouter, client: RunpodApi, sleeps: list[float]
) -> None:
    router.post(PODS).mock(return_value=problem(503, "unavailable"))
    with pytest.raises(RunpodApiError, match="find_pod") as exc:
        client.create_pod(SPEC, JOB, COMMAND)
    assert exc.value.status == 503
    assert len(router.calls) == 1  # a retry could create (and bill) a second pod
    assert sleeps == []


def test_create_retries_429_honouring_retry_after(
    router: respx.MockRouter, client: RunpodApi, sleeps: list[float]
) -> None:
    router.post(PODS).mock(
        side_effect=[
            httpx.Response(
                429,
                json={"title": "t", "status": 429, "detail": "slow down"},
                headers={"Retry-After": "2"},
            ),
            httpx.Response(201, json=pod_json()),
        ]
    )
    assert client.create_pod(SPEC, JOB, COMMAND).id == "pod1"
    assert sleeps == [2.0]


def test_create_rejects_empty_command(client: RunpodApi) -> None:
    with pytest.raises(ComputeError):
        client.create_pod(SPEC, JOB, [])


# ---- get / list / find ----------------------------------------------------------------


def test_get_pod_and_not_found(router: respx.MockRouter, client: RunpodApi) -> None:
    router.get(f"{PODS}/pod1").respond(200, json=pod_json(status="EXITED"))
    router.get(f"{PODS}/nope").mock(return_value=problem(404, "pod not found"))
    pod = client.get_pod("pod1")
    assert pod.status == "EXITED"
    assert pod.finished
    with pytest.raises(RunpodApiError) as exc:
        client.get_pod("nope")
    assert exc.value.status == 404


def test_list_pods_follows_pagination(router: respx.MockRouter, client: RunpodApi) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("cursor") == "c2":
            return httpx.Response(
                200,
                json={
                    "pods": [pod_json("p3", "other")],
                    "pagination": {"nextCursor": None, "hasNextPage": False},
                },
            )
        return httpx.Response(
            200,
            json={
                "pods": [pod_json("p1", "a-1"), pod_json("p2", "a-2")],
                "pagination": {"nextCursor": "c2", "hasNextPage": True},
            },
        )

    route = router.get(PODS).mock(side_effect=handler)
    assert [p.id for p in client.list_pods()] == ["p1", "p2", "p3"]
    assert [p.id for p in client.list_pods(name_prefix="a-")] == ["p1", "p2"]
    assert route.call_count == 4


def test_find_pod_requires_exact_name(router: respx.MockRouter, client: RunpodApi) -> None:
    router.get(PODS).respond(
        200,
        json={
            "pods": [pod_json("p1", JOB + "-extra"), pod_json("p2", JOB)],
            "pagination": {"nextCursor": None, "hasNextPage": False},
        },
    )
    found = client.find_pod(JOB)
    assert found is not None
    assert found.id == "p2"
    assert client.find_pod("missing") is None


def test_get_retries_5xx_then_gives_up(router: respx.MockRouter, sleeps: list[float]) -> None:
    route = router.get(f"{PODS}/pod1").mock(return_value=problem(503, "down"))
    with RunpodApi(KEY, max_retries=2, sleep=sleeps.append) as c, pytest.raises(RunpodApiError):
        c.get_pod("pod1")
    assert route.call_count == 3
    assert sleeps == [1.0, 2.0]  # exponential backoff


def test_get_retry_then_success(
    router: respx.MockRouter, client: RunpodApi, sleeps: list[float]
) -> None:
    router.get(f"{PODS}/pod1").mock(
        side_effect=[problem(502, "bad gateway"), httpx.Response(200, json=pod_json())]
    )
    assert client.get_pod("pod1").id == "pod1"
    assert sleeps == [1.0]


# ---- terminate ------------------------------------------------------------------------


def test_terminate_204(router: respx.MockRouter, client: RunpodApi) -> None:
    route = router.delete(f"{PODS}/pod1").respond(204)
    assert client.terminate_pod("pod1") is True
    assert route.call_count == 1


def test_terminate_404_means_already_gone(router: respx.MockRouter, client: RunpodApi) -> None:
    router.delete(f"{PODS}/pod1").mock(return_value=problem(404, "not found"))
    assert client.terminate_pod("pod1") is False


def test_terminate_409_raises(router: respx.MockRouter, client: RunpodApi) -> None:
    router.delete(f"{PODS}/pod1").mock(return_value=problem(409, "belongs to a cluster"))
    with pytest.raises(RunpodApiError, match="cluster"):
        client.terminate_pod("pod1")


def test_terminate_retries_5xx(
    router: respx.MockRouter, client: RunpodApi, sleeps: list[float]
) -> None:
    router.delete(f"{PODS}/pod1").mock(side_effect=[problem(500, "oops"), httpx.Response(204)])
    assert client.terminate_pod("pod1") is True
    assert len(sleeps) == 1


# ---- error mapping and secrecy ----------------------------------------------------------


@pytest.mark.parametrize("status", [401, 403])
def test_auth_errors_hint_at_key(router: respx.MockRouter, client: RunpodApi, status: int) -> None:
    router.get(f"{PODS}/pod1").mock(return_value=problem(status, "access denied"))
    with pytest.raises(RunpodApiError, match="API key") as exc:
        client.get_pod("pod1")
    assert exc.value.status == status
    assert "access denied" in str(exc.value)


def test_429_error_mentions_retry_after_after_retries(
    router: respx.MockRouter, sleeps: list[float]
) -> None:
    router.get(f"{PODS}/pod1").mock(
        return_value=httpx.Response(
            429,
            json={"title": "t", "status": 429, "detail": "too many"},
            headers={"Retry-After": "7"},
        )
    )
    with (
        RunpodApi(KEY, max_retries=1, sleep=sleeps.append) as c,
        pytest.raises(RunpodApiError) as exc,
    ):
        c.get_pod("pod1")
    assert "retry after 7s" in str(exc.value)
    assert sleeps == [7.0]


def test_error_with_non_json_body(router: respx.MockRouter, client: RunpodApi) -> None:
    router.get(f"{PODS}/pod1").mock(return_value=httpx.Response(404, text="plain not found"))
    with pytest.raises(RunpodApiError, match="plain not found"):
        client.get_pod("pod1")


def test_error_code_is_exposed(router: respx.MockRouter, client: RunpodApi) -> None:
    router.get(f"{PODS}/pod1").mock(return_value=problem(409, "limit", code="gpu_limit"))
    with pytest.raises(RunpodApiError) as exc:
        client.get_pod("pod1")
    assert exc.value.code == "gpu_limit"


def test_api_key_never_leaks(router: respx.MockRouter, client: RunpodApi) -> None:
    router.get(f"{PODS}/boom").mock(side_effect=httpx.ConnectError("connection refused"))
    router.get(f"{PODS}/bad").mock(return_value=problem(401, "bad token"))
    with pytest.raises(ComputeError) as net:
        client.get_pod("boom")
    with pytest.raises(RunpodApiError) as bad:
        client.get_pod("bad")
    for text in (repr(client), str(net.value), repr(net.value), str(bad.value), repr(bad.value)):
        assert KEY not in text
    assert "ConnectError" in str(net.value)


def test_injected_client_is_not_mutated_or_closed(router: respx.MockRouter) -> None:
    shared = httpx.Client()
    router.get(f"{PODS}/pod1").respond(200, json=pod_json())
    with RunpodApi(KEY, client=shared) as c:
        c.get_pod("pod1")
    assert "authorization" not in shared.headers
    assert not shared.is_closed
    shared.close()


# ---- config ---------------------------------------------------------------------------


def test_api_key_env_wins_over_file(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text("apikey = 'from-file'\n")
    assert config.load_api_key({"RUNPOD_API_KEY": " from-env "}, cfg) == "from-env"


def test_api_key_from_toml(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text("apikey = 'from-file'\napiurl = 'https://x'\n")
    assert config.load_api_key({}, cfg) == "from-file"


def test_api_key_missing_has_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(ComputeError, match="RUNPOD_API_KEY") as exc:
        config.load_api_key({}, tmp_path / "nope.toml")
    assert "runpodctl doctor" in str(exc.value)


def test_api_key_unreadable_toml_does_not_echo_contents(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text("apikey = 'sekret-value' !!! not toml")
    with pytest.raises(ComputeError) as exc:
        config.load_api_key({}, cfg)
    assert "sekret-value" not in str(exc.value)


def test_runpod_config_from_env_defaults_and_volume_ref() -> None:
    cfg = config.RunpodConfig.from_env(
        {"CHASM_RUNPOD_VOLUME_ID": "vol9", "CHASM_RUNPOD_DATACENTER": "US-CA-2"}
    )
    assert cfg.image == config.DEFAULT_IMAGE
    assert cfg.s3_access_key is None
    assert cfg.volume_ref() == VolumeRef("vol9", "US-CA-2", "/workspace")
    assert cfg.volume_ref("/data").mount_path == "/data"


def test_runpod_config_reads_everything_and_hides_secrets() -> None:
    cfg = config.RunpodConfig.from_env(
        {
            "CHASM_RUNPOD_VOLUME_ID": "vol9",
            "CHASM_RUNPOD_DATACENTER": "US-CA-2",
            "CHASM_RUNPOD_IMAGE": "my/img:1",
            "CHASM_RUNPOD_S3_ACCESS_KEY": "AKIA-ACCESS",
            "CHASM_RUNPOD_S3_SECRET_KEY": "s3-SECRET",
        }
    )
    assert (cfg.image, cfg.s3_access_key, cfg.s3_secret_key) == (
        "my/img:1",
        "AKIA-ACCESS",
        "s3-SECRET",
    )
    assert "AKIA-ACCESS" not in repr(cfg)
    assert "s3-SECRET" not in repr(cfg)


def test_runpod_config_missing_vars_named() -> None:
    with pytest.raises(ComputeError) as exc:
        config.RunpodConfig.from_env({})
    assert "CHASM_RUNPOD_VOLUME_ID" in str(exc.value)
    assert "CHASM_RUNPOD_DATACENTER" in str(exc.value)
