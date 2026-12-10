"""REST v2 /network-volumes (list, create), against the live OpenAPI schema, offline."""

import json
from collections.abc import Iterator

import httpx
import pytest
import respx

from chasm.compute import ComputeError
from chasm.compute.runpod.api import API_BASE, RunpodApi, RunpodApiError

URL = f"{API_BASE}/network-volumes"


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as r:
        yield r


@pytest.fixture
def api() -> Iterator[RunpodApi]:
    with RunpodApi("key", sleep=lambda _: None) as c:
        yield c


def vol(i: str = "v1", size: int = 10, dc: str = "US-KS-2") -> dict[str, object]:
    return {"id": i, "name": f"n-{i}", "size": size, "dataCenter": dc, "type": "STANDARD"}


def test_list_volumes_follows_pagination(router: respx.MockRouter, api: RunpodApi) -> None:
    route = router.get(URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "networkVolumes": [vol("a")],
                    "pagination": {"hasNextPage": True, "nextCursor": "c2"},
                },
            ),
            httpx.Response(
                200,
                json={"networkVolumes": [vol("b", 20)], "pagination": {"hasNextPage": False}},
            ),
        ]
    )
    vols = api.list_volumes()
    assert [(v.id, v.size_gb, v.datacenter, v.type) for v in vols] == [
        ("a", 10, "US-KS-2", "STANDARD"),
        ("b", 20, "US-KS-2", "STANDARD"),
    ]
    assert route.calls[1].request.url.params["cursor"] == "c2"
    assert route.calls[0].request.headers["Authorization"] == "Bearer key"


def test_list_volumes_error(router: respx.MockRouter, api: RunpodApi) -> None:
    router.get(URL).mock(return_value=httpx.Response(401, json={"title": "Unauthorized"}))
    with pytest.raises(RunpodApiError, match=r"401.*Check your API key"):
        api.list_volumes()


def test_create_volume_sends_the_spec_body(router: respx.MockRouter, api: RunpodApi) -> None:
    route = router.post(URL).mock(return_value=httpx.Response(201, json=vol("new", 15, "EU-RO-1")))
    created = api.create_volume("chasm", 15, "EU-RO-1")
    assert (created.id, created.size_gb, created.datacenter) == ("new", 15, "EU-RO-1")
    assert json.loads(route.calls[0].request.content) == {
        "name": "chasm",
        "size": 15,
        "dataCenter": "EU-RO-1",
    }


def test_create_volume_validation_error(router: respx.MockRouter, api: RunpodApi) -> None:
    router.post(URL).mock(return_value=httpx.Response(422, json={"detail": "size too small"}))
    with pytest.raises(RunpodApiError, match=r"422: size too small"):
        api.create_volume("x", 1, "EU-RO-1")


def test_create_volume_is_not_retried_on_server_error(
    router: respx.MockRouter, api: RunpodApi
) -> None:
    route = router.post(URL).mock(return_value=httpx.Response(503, json={"detail": "busy"}))
    with pytest.raises(ComputeError, match="may still have been created"):
        api.create_volume("x", 10, "EU-RO-1")
    assert route.call_count == 1
