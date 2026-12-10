"""Runpod REST v2 pod API (https://api.runpod.io/v2): create, inspect, list, terminate.

Behaviour follows the live OpenAPI spec:
- `POST /pods` places exactly one GPU type (`gpu.id`) and never falls back, so a preference
  list is a loop of creates: a 400 means "this GPU/data-center can't be placed, try the next";
  a 422 is a bad request and is never retried; a 409 is an account limit and stops the loop.
- A pod whose container exits goes to `EXITED`; the spec says a stopped pod "isn't billed for
  compute, only for its volume disk". `DELETE /pods/{id}` terminates it and merely *detaches*
  a network volume (the volume and its data survive).
- Create is not idempotent, so it is never retried on 5xx (the pod may exist: look it up with
  `find_pod(job_id)`); it only retries 429, which means the request was rejected unprocessed.

No typer/rich here: this is the domain layer.
"""

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from types import TracebackType
from typing import Any, Self

import httpx

from chasm.compute.base import ComputeError
from chasm.compute.runpod.config import DEFAULT_IMAGE
from chasm.compute.spec import JobSpec

log = logging.getLogger(__name__)

API_BASE = "https://api.runpod.io/v2"
TIMEOUT = httpx.Timeout(30.0, read=60.0)
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_RETRY_WAIT = 60.0
MAX_PAGES = 100

# Pod lifecycle statuses (PodStatus in the spec). Kept as strings so new values don't break us.
PROVISIONING = "PROVISIONING"
STARTING = "STARTING"
RUNNING = "RUNNING"
EXITED = "EXITED"
ERROR = "ERROR"
TERMINATED = "TERMINATED"
QUEUED = "QUEUED"  # not a pod status: a 202 QueuedPod, no pod exists yet


class RunpodApiError(ComputeError):
    """An error response from the Runpod API. `status` is the HTTP status."""

    def __init__(self, message: str, *, status: int, code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass(frozen=True)
class PodInfo:
    id: str
    name: str
    status: str
    cost: float | None = None  # hourly compute rate; not billed while EXITED
    gpu: str | None = None  # e.g. "NVIDIA GeForce RTX 4090 x1"
    created_at: datetime | None = None
    started_at: datetime | None = None
    queued: bool = False  # True: `id` is a queued-pod id and no pod exists yet

    @property
    def finished(self) -> bool:
        """The container is no longer running (cleanly or not) or the pod is gone."""
        return self.status in (EXITED, ERROR, TERMINATED)


@dataclass(frozen=True)
class GpuOffer:
    """One GPU type from the catalog, priced per GPU-hour for the requested cloud."""

    id: str  # what `JobSpec.gpu_types` takes, e.g. "NVIDIA A40"
    name: str
    memory_gb: int
    price: float | None  # USD per GPU-hour
    availability: str | None = None  # LOW / MEDIUM / HIGH; None if not requested
    datacenters: Mapping[str, str] = field(default_factory=dict)  # dc id -> availability


@dataclass(frozen=True)
class VolumeInfo:
    id: str
    name: str
    size_gb: int
    datacenter: str
    type: str | None = None  # STANDARD / HIGH_PERFORMANCE


def make_client() -> httpx.Client:
    return httpx.Client(timeout=TIMEOUT, headers={"User-Agent": "chasm"})


def _time(value: object) -> datetime | None:
    return datetime.fromisoformat(value) if isinstance(value, str) and value else None


def _pod_info(data: Mapping[str, Any], *, queued: bool = False) -> PodInfo:
    gpu = data.get("gpu")
    gpu_text = None
    if isinstance(gpu, Mapping) and gpu.get("id"):
        gpu_text = f"{gpu['id']} x{gpu.get('count', 1)}"
    cost = data.get("cost")
    return PodInfo(
        id=str(data["id"]),
        name=str(data.get("name", "")),
        status=QUEUED if queued else str(data.get("status", "")),
        cost=float(cost) if isinstance(cost, int | float) else None,
        gpu=gpu_text,
        created_at=_time(data.get("createdAt")),
        started_at=_time(data.get("startedAt")),
        queued=queued,
    )


def _volume_info(data: Mapping[str, Any]) -> VolumeInfo:
    return VolumeInfo(
        id=str(data["id"]),
        name=str(data.get("name", "")),
        size_gb=int(data.get("size") or 0),
        datacenter=str(data.get("dataCenter", "")),
        type=str(data["type"]) if data.get("type") else None,
    )


def _error(resp: httpx.Response) -> RunpodApiError:
    """Turn an RFC 7807 problem response into an error carrying the API's own message."""
    title = detail = code = None
    errors: list[str] = []
    try:
        body = resp.json()
        title, detail, code = body.get("title"), body.get("detail"), body.get("code")
        for item in body.get("errors") or []:
            errors.append(item if isinstance(item, str) else json.dumps(item))
    except (ValueError, AttributeError):
        detail = resp.text[:200] or None

    message = f"Runpod API {resp.status_code}: {detail or title or resp.reason_phrase}"
    if errors:
        message += " (" + "; ".join(errors[:5]) + ")"
    if resp.status_code in (401, 403):
        message += ". Check your API key (RUNPOD_API_KEY or ~/.runpod/config.toml)."
    elif resp.status_code == 429:
        wait = resp.headers.get("Retry-After")
        message += f". Rate limited; retry{f' after {wait}s' if wait else ' later'}."
    return RunpodApiError(message, status=resp.status_code, code=code)


class RunpodApi:
    """Thin client for the pod endpoints. The API key is sent per request and never stored
    on the (possibly shared) httpx client, nor shown in `repr`."""

    def __init__(
        self,
        api_key: str,
        client: httpx.Client | None = None,
        *,
        default_image: str = DEFAULT_IMAGE,
        base_url: str = API_BASE,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key
        self._owns_client = client is None
        self._client = client or make_client()
        self._default_image = default_image
        self._base_url = base_url.rstrip("/")
        self._max_retries = max_retries
        self._sleep = sleep

    def __repr__(self) -> str:
        return f"RunpodApi(base_url={self._base_url!r})"

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # ---- transport ----------------------------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        retry_server_errors: bool = True,
    ) -> httpx.Response:
        """Send a request, retrying 429 (and 5xx when `retry_server_errors`) with backoff.

        Returns the final response, error or not; callers decide which statuses are errors.
        """
        retryable = RETRY_STATUSES if retry_server_errors else frozenset({429})
        attempt = 0
        while True:
            try:
                resp = self._client.request(
                    method,
                    f"{self._base_url}{path}",
                    json=json_body,
                    params=params,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                )
            except httpx.HTTPError as exc:
                # Message only: never include the request (and its Authorization header).
                raise ComputeError(
                    f"Could not reach Runpod ({type(exc).__name__}): {exc}"
                ) from None
            if resp.status_code not in retryable or attempt >= self._max_retries:
                return resp
            delay = self._delay(attempt, resp.headers.get("Retry-After"))
            log.info("Runpod returned %s; retrying in %.1fs", resp.status_code, delay)
            self._sleep(delay)
            attempt += 1

    @staticmethod
    def _delay(attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(max(float(retry_after), 0.0), MAX_RETRY_WAIT)
            except ValueError:
                pass
        return min(2.0**attempt, MAX_RETRY_WAIT)

    # ---- catalog ------------------------------------------------------------------------

    def gpu_offers(
        self, *, cloud: str = "SECURE", count: int = 1, availability: bool = True
    ) -> list[GpuOffer]:
        """GPU catalog, cheapest first. With `availability`, each offer also carries current
        stock overall and per data center for pods (an extra, slower query)."""
        params: dict[str, Any] = {}
        if availability:
            params = {"include": "AVAILABILITY", "product": "POD", "cloud": cloud, "count": count}
        resp = self._request("GET", "/catalog/gpus", params=params)
        if resp.status_code != 200:
            raise _error(resp)
        key = cloud.lower()
        offers = [
            GpuOffer(
                id=str(g["id"]),
                name=str(g.get("name", g["id"])),
                memory_gb=int(g.get("memory") or 0),
                price=(g.get("price") or {}).get(key),
                availability=g.get("availability"),
                datacenters={d["id"]: d.get("availability", "") for d in g.get("dataCenters", [])},
            )
            for g in resp.json().get("gpus", [])
        ]
        return sorted(offers, key=lambda o: (o.price is None, o.price or 0.0, o.id))

    # ---- network volumes ----------------------------------------------------------------

    def list_volumes(self) -> list[VolumeInfo]:
        """All network volumes on the account (following pagination)."""
        volumes: list[VolumeInfo] = []
        cursor: str | None = None
        for _ in range(MAX_PAGES):
            params: dict[str, Any] = {"cursor": cursor} if cursor else {}
            resp = self._request("GET", "/network-volumes", params=params)
            if resp.status_code != 200:
                raise _error(resp)
            body = resp.json()
            volumes.extend(_volume_info(v) for v in body.get("networkVolumes", []))
            page = body.get("pagination") or {}
            cursor = page.get("nextCursor")
            if not page.get("hasNextPage") or not cursor:
                break
        return volumes

    def create_volume(self, name: str, size_gb: int, datacenter: str) -> VolumeInfo:
        """Create a network volume (billed monthly by size until deleted). Not retried on 5xx:
        a retry could create a second, billed volume."""
        resp = self._request(
            "POST",
            "/network-volumes",
            json_body={"name": name, "size": size_gb, "dataCenter": datacenter},
            retry_server_errors=False,
        )
        if resp.status_code != 201:
            err = _error(resp)
            if resp.status_code >= 500:
                raise RunpodApiError(
                    f"{err} The volume may still have been created: "
                    "check `chasm runpod volume list`.",
                    status=err.status,
                    code=err.code,
                )
            raise err
        return _volume_info(resp.json())

    # ---- pods ---------------------------------------------------------------------------

    def create_pod(
        self, spec: JobSpec, job_id: str, command: Sequence[str], *, queue: bool = False
    ) -> PodInfo:
        """Create the job's pod, trying `spec.gpu_types` in order until one can be placed.

        `command` is the full argv the container runs; it is sent as `entrypoint` (first
        element) plus `cmd` (the rest) so it overrides the image's own startup regardless of
        whether the image defines an ENTRYPOINT. The pod is named `job_id`.

        With `queue=True` a placement failure queues the request instead (a 202): the result
        then has `queued=True` and no pod exists yet.
        """
        if not command:
            raise ComputeError("command must not be empty")
        last: RunpodApiError | None = None
        for gpu_id in spec.gpu_types:
            resp = self._request(
                "POST",
                "/pods",
                json_body=self._create_body(spec, job_id, command, gpu_id, queue),
                retry_server_errors=False,  # not idempotent: a retry could bill a second pod
            )
            if resp.status_code == 201:
                return _pod_info(resp.json())
            if resp.status_code == 202:
                return _pod_info(resp.json(), queued=True)
            err = _error(resp)
            if resp.status_code != 400:
                if resp.status_code >= 500:
                    err = RunpodApiError(
                        f"{err} The pod may still have been created; "
                        f"check with find_pod({job_id!r}).",
                        status=err.status,
                        code=err.code,
                    )
                raise err
            log.info("No placement for %s in %s: %s", gpu_id, spec.volume.datacenter, err)
            last = err
        tried = ", ".join(spec.gpu_types)
        raise RunpodApiError(
            f"No GPU could be placed in {spec.volume.datacenter} (tried: {tried}). "
            f"Last error: {last}",
            status=400,
            code=last.code if last else None,
        )

    def _create_body(
        self, spec: JobSpec, job_id: str, command: Sequence[str], gpu_id: str, queue: bool
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "name": job_id,
            "image": spec.image or self._default_image,
            "entrypoint": [command[0]],
            "cmd": list(command[1:]),
            "env": dict(spec.env),
            "disk": spec.container_disk_gb,
            "cloud": spec.cloud,
            "gpu": {"id": gpu_id, "count": spec.gpu_count},
            # A network volume pins the pod to its data center.
            "dataCenterIds": [spec.volume.datacenter],
            "mounts": {"network": [{"volumeId": spec.volume.id, "path": spec.volume.mount_path}]},
        }
        if queue:
            body["queue"] = {}
        return body

    def get_pod(self, pod_id: str) -> PodInfo:
        resp = self._request("GET", f"/pods/{pod_id}")
        if resp.status_code != 200:
            raise _error(resp)
        return _pod_info(resp.json())

    def list_pods(self, name_prefix: str | None = None) -> list[PodInfo]:
        """All pods (following pagination), optionally only those whose name starts with
        `name_prefix`. Cluster member pods are excluded (the API default)."""
        pods: list[PodInfo] = []
        cursor: str | None = None
        for _ in range(MAX_PAGES):
            params: dict[str, Any] = {"cursor": cursor} if cursor else {}
            resp = self._request("GET", "/pods", params=params)
            if resp.status_code != 200:
                raise _error(resp)
            body = resp.json()
            pods.extend(_pod_info(p) for p in body.get("pods", []))
            page = body.get("pagination") or {}
            cursor = page.get("nextCursor")
            if not page.get("hasNextPage") or not cursor:
                break
        if name_prefix is not None:
            pods = [p for p in pods if p.name.startswith(name_prefix)]
        return pods

    def find_pod(self, job_id: str) -> PodInfo | None:
        """The pod named exactly `job_id`, or None. Terminated pods no longer appear."""
        return next((p for p in self.list_pods(name_prefix=job_id) if p.name == job_id), None)

    def terminate_pod(self, pod_id: str) -> bool:
        """Permanently delete the pod (a network volume is detached, not deleted).

        Returns True if it was deleted, False if it was already gone (404).
        """
        resp = self._request("DELETE", f"/pods/{pod_id}")
        if resp.status_code in (200, 204):
            return True
        if resp.status_code == 404:
            return False
        raise _error(resp)
