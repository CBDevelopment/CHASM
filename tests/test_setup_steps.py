"""Each Runpod setup step's check, against a faked Runpod API and a fake S3 client."""

from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx
from botocore.exceptions import ClientError

from chasm.setup import steps
from chasm.setup.steps import Context, run_checks

API = steps.API_BASE
KEY = "CANARYAPIKEY-not-real-0123456789"
S3_ACCESS = "user_CANARYACCESS0123456789ab"
S3_SECRET = "rps_CANARYSECRET0123456789abcdef"
VOLUME = "vol123abc"

GOOD_ENV = {
    "RUNPOD_API_KEY": KEY,
    "CHASM_RUNPOD_S3_ACCESS_KEY": S3_ACCESS,
    "CHASM_RUNPOD_S3_SECRET_KEY": S3_SECRET,
    "CHASM_RUNPOD_VOLUME_ID": VOLUME,
    "CHASM_RUNPOD_DATACENTER": "EU-RO-1",
}


class FakeS3:
    def __init__(self, error_code: str | None = None) -> None:
        self.error_code = error_code
        self.calls: list[dict[str, Any]] = []

    def list_objects_v2(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.error_code:
            raise ClientError({"Error": {"Code": self.error_code, "Message": "nope"}}, "List")
        return {"KeyCount": 0}


@pytest.fixture
def api() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.get(f"{API}/billing/balance").respond(json={"balance": 12.5})
        router.get(f"{API}/network-volumes").respond(
            json={
                "networkVolumes": [
                    {"id": VOLUME, "name": "chasm", "size": 10, "dataCenter": "EU-RO-1"}
                ],
                "pagination": {"hasNextPage": False},
            }
        )
        yield router


def ctx(env: dict[str, str] | None = None, s3: FakeS3 | None = None) -> Context:
    fake = s3 or FakeS3()
    return Context(
        env=GOOD_ENV if env is None else env,
        http=httpx.Client(),
        s3_factory=lambda dc, a, s: fake,
    )


def states(context: Context) -> dict[str, str]:
    return {r.step.id: r.status.state for r in run_checks(context)}


def all_text(context: Context) -> str:
    return "\n".join(f"{r.status.detail}|{r.step.instructions}" for r in run_checks(context))


def test_everything_ok(api: respx.MockRouter) -> None:
    s3 = FakeS3()
    results = run_checks(ctx(s3=s3))
    assert [r.status.state for r in results if r.step.required] == ["ok"] * 6
    assert s3.calls == [{"Bucket": VOLUME, "MaxKeys": 1}]
    assert steps.is_ready(results)


def test_no_api_key_blocks_the_steps_that_need_it(api: respx.MockRouter) -> None:
    env = {k: v for k, v in GOOD_ENV.items() if k != "RUNPOD_API_KEY"}
    got = states(ctx(env))
    assert got["account"] == "missing" and got["api_key"] == "missing"
    assert got["s3_keys"] == "ok"  # a shape check needs no network
    assert got["volume"] == "blocked" and got["datacenter"] == "blocked"
    assert got["s3_access"] == "blocked"
    assert api.calls.call_count == 0  # no key: nothing was sent


def test_invalid_key_is_rejected(api: respx.MockRouter) -> None:
    api.get(f"{API}/billing/balance").respond(401, json={"title": "Unauthorized"})
    got = states(ctx())
    assert got["api_key"] == "missing" and got["volume"] == "blocked"


def test_no_credit(api: respx.MockRouter) -> None:
    api.get(f"{API}/billing/balance").respond(json={"balance": 0})
    got = states(ctx())
    assert got["account"] == "missing"
    assert got["api_key"] == "ok"  # the key itself is fine
    assert steps.first_unmet(run_checks(ctx())).step.id == "account"  # type: ignore[union-attr]


def test_unknown_balance_shape_still_counts_as_an_account(api: respx.MockRouter) -> None:
    api.get(f"{API}/billing/balance").respond(json={"something": "else"})
    assert states(ctx())["account"] == "ok"


def test_unreachable_runpod(api: respx.MockRouter) -> None:
    api.get(f"{API}/billing/balance").mock(side_effect=httpx.ConnectError("down"))
    got = states(ctx())
    assert got["api_key"] == "missing" and got["volume"] == "blocked"


def test_no_volume_configured(api: respx.MockRouter) -> None:
    env = {k: v for k, v in GOOD_ENV.items() if k != "CHASM_RUNPOD_VOLUME_ID"}
    got = states(ctx(env))
    assert got["volume"] == "missing" and got["s3_access"] == "blocked"


def test_volume_not_on_the_account(api: respx.MockRouter) -> None:
    api.get(f"{API}/network-volumes").respond(json={"networkVolumes": []})
    assert states(ctx())["volume"] == "missing"


def test_volume_listing_follows_pagination(api: respx.MockRouter) -> None:
    api.get(f"{API}/network-volumes", params={"cursor": "c2"}).respond(
        json={"networkVolumes": [{"id": VOLUME, "dataCenter": "EU-RO-1"}]}
    )
    api.get(f"{API}/network-volumes", params__eq=None).respond(
        json={
            "networkVolumes": [{"id": "other", "dataCenter": "EU-RO-1"}],
            "pagination": {"hasNextPage": True, "nextCursor": "c2"},
        }
    )
    assert states(ctx())["volume"] == "ok"


def test_wrong_datacenter(api: respx.MockRouter) -> None:
    got = states(ctx({**GOOD_ENV, "CHASM_RUNPOD_DATACENTER": "EU-CZ-1"}))
    assert got["datacenter"] == "missing" and got["s3_access"] == "blocked"


def test_datacenter_without_an_s3_api(api: respx.MockRouter) -> None:
    api.get(f"{API}/network-volumes").respond(
        json={"networkVolumes": [{"id": VOLUME, "dataCenter": "CA-MTL-1"}]}
    )
    status = {
        r.step.id: r.status
        for r in run_checks(ctx({**GOOD_ENV, "CHASM_RUNPOD_DATACENTER": "CA-MTL-1"}))
    }
    assert status["datacenter"].state == "missing"
    assert "no S3 API" in status["datacenter"].detail


@pytest.mark.parametrize(
    ("access", "secret", "fragment"),
    [
        ("", S3_SECRET, "CHASM_RUNPOD_S3_ACCESS_KEY is not set"),
        (S3_ACCESS, "", "CHASM_RUNPOD_S3_SECRET_KEY is not set"),
        (KEY, S3_SECRET, "should start with user_"),
        (S3_ACCESS, KEY, "should start with rps_"),
    ],
)
def test_bad_s3_key_shapes(api: respx.MockRouter, access: str, secret: str, fragment: str) -> None:
    env = {**GOOD_ENV, "CHASM_RUNPOD_S3_ACCESS_KEY": access, "CHASM_RUNPOD_S3_SECRET_KEY": secret}
    status = {r.step.id: r.status for r in run_checks(ctx(env))}
    assert status["s3_keys"].state == "missing"
    assert fragment in status["s3_keys"].detail
    assert status["s3_access"].state == "blocked"


@pytest.mark.parametrize("code", ["InvalidAccessKeyId", "SignatureDoesNotMatch", "AccessDenied"])
def test_s3_keys_rejected_by_the_volume(api: respx.MockRouter, code: str) -> None:
    status = {r.step.id: r.status for r in run_checks(ctx(s3=FakeS3(code)))}
    assert status["s3_access"].state == "missing"
    assert "rejected" in status["s3_access"].detail


def test_s3_unknown_bucket_and_unreachable(api: respx.MockRouter) -> None:
    assert (
        "volume id"
        in {r.step.id: r.status for r in run_checks(ctx(s3=FakeS3("NoSuchBucket")))}[
            "s3_access"
        ].detail
    )

    def boom(dc: str, a: str, s: str) -> Any:
        raise OSError(f"cannot connect with {a}")

    c = Context(env=GOOD_ENV, http=httpx.Client(), s3_factory=boom)
    detail = {r.step.id: r.status for r in run_checks(c)}["s3_access"].detail
    assert "could not reach" in detail and S3_ACCESS not in detail


def test_optional_steps_do_not_block_ready(api: respx.MockRouter) -> None:
    results = run_checks(ctx())
    optional = {r.step.id: r.status.state for r in results if not r.step.required}
    assert optional == {"gpu_types": "missing", "limits": "missing"}
    assert steps.is_ready(results)


def test_limits_validation(api: respx.MockRouter) -> None:
    for value, state in [("2", "ok"), ("0", "missing"), ("abc", "missing")]:
        assert states(ctx({**GOOD_ENV, "CHASM_GPU_MAX_HOURS": value}))["limits"] == state
    assert states(ctx({**GOOD_ENV, "CHASM_GPU_TYPES": "NVIDIA RTX A4000"}))["gpu_types"] == "ok"


def test_no_check_ever_prints_a_secret(api: respx.MockRouter) -> None:
    for context in (ctx(), ctx(s3=FakeS3("AccessDenied")), ctx({**GOOD_ENV, "RUNPOD_API_KEY": ""})):
        text = all_text(context)
        for canary in (KEY, S3_ACCESS, S3_SECRET):
            assert canary not in text


def test_checks_only_read(api: respx.MockRouter) -> None:
    run_checks(ctx())
    assert {c.request.method for c in api.calls} == {"GET"}


def test_env_block_has_placeholders_for_keys_and_real_non_secrets(api: respx.MockRouter) -> None:
    block = steps.env_block(ctx())
    assert f"CHASM_RUNPOD_VOLUME_ID={VOLUME}" in block
    assert "CHASM_RUNPOD_DATACENTER=EU-RO-1" in block
    assert block.count("<paste from the console>") == 3
    for canary in (KEY, S3_ACCESS, S3_SECRET):
        assert canary not in block


def test_env_block_finds_the_volume_named_chasm(api: respx.MockRouter) -> None:
    env = {"RUNPOD_API_KEY": KEY}
    block = steps.env_block(ctx(env))
    assert f"CHASM_RUNPOD_VOLUME_ID={VOLUME}" in block


def test_step_list_is_well_formed() -> None:
    ids = [s.id for s in steps.STEPS]
    assert ids == [
        "account",
        "api_key",
        "s3_keys",
        "volume",
        "datacenter",
        "s3_access",
        "gpu_types",
        "limits",
    ]
    assert len(set(ids)) == len(ids)
    for step in steps.STEPS:
        assert step.requires in {"human", "chasm"} and step.instructions and step.title
        assert all(n in ids[: ids.index(step.id)] for n in step.needs)
