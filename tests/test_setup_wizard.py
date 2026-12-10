"""The interactive `chasm runpod setup` wizard: every branch, with fakes and no network.

REST is faked with respx, S3 with a fake client, the browser with a recording opener, and the
person with CliRunner `input=` (hidden prompts read from it too, and are not echoed).
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner

from chasm.cli import app
from chasm.commands import runpod_setup, runpod_wizard
from chasm.compute.runpod.api import GpuOffer
from chasm.settings import parse_env_text
from chasm.setup.steps import API_BASE as API
from tests.test_setup_steps import KEY, S3_ACCESS, S3_SECRET, VOLUME, FakeS3

runner = CliRunner()
BAD_KEY = "WRONGKEY-canary-0123456789abcdef"
BAD_ACCESS = "user_WRONGACCESS0123456789abc"
BAD_SECRET = "rps_WRONGSECRET0123456789abcdef"
ALL_CANARIES = (KEY, S3_ACCESS, S3_SECRET, BAD_KEY, BAD_ACCESS, BAD_SECRET)
NAMES = (
    "RUNPOD_API_KEY",
    "CHASM_RUNPOD_S3_ACCESS_KEY",
    "CHASM_RUNPOD_S3_SECRET_KEY",
    "CHASM_RUNPOD_VOLUME_ID",
    "CHASM_RUNPOD_DATACENTER",
    "CHASM_GPU_TYPES",
    "CHASM_GPU_MAX_HOURS",
)


def gpu(id_: str, mem: int, price: float, dc: dict[str, str] | None = None) -> dict[str, Any]:
    where = {"EU-RO-1": "HIGH"} if dc is None else dc
    return {
        "id": id_,
        "name": id_,
        "memory": mem,
        "price": {"secure": price},
        "availability": "HIGH",
        "dataCenters": [{"id": k, "availability": v} for k, v in where.items()],
    }


@dataclass
class World:
    """What the fake Runpod account looks like. Tests change fields before invoking."""

    balance: float = 5.0
    volumes: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {"id": VOLUME, "name": "chasm", "size": 10, "dataCenter": "EU-RO-1"}
        ]
    )
    gpus: list[dict[str, Any]] = field(
        default_factory=lambda: [
            gpu("NVIDIA RTX A4000", 16, 0.17),
            gpu("NVIDIA RTX A5000", 24, 0.27),
            gpu("NVIDIA A40", 48, 0.35),
            gpu("NVIDIA H100", 80, 2.0),
            gpu("NVIDIA GONE", 24, 0.30, {"EU-RO-1": "NONE"}),
        ]
    )
    s3_good_secret: str = S3_SECRET
    posts: list[dict[str, Any]] = field(default_factory=list)
    s3_attempts: list[str] = field(default_factory=list)
    opened: list[str] = field(default_factory=list)
    router: respx.MockRouter | None = None


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[World]:
    w = World()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("chasm.ui.is_interactive", lambda: True)

    def open_browser(url: str) -> bool:
        w.opened.append(url)
        return True

    monkeypatch.setattr(runpod_setup, "_open_browser", open_browser)

    def good(request: httpx.Request) -> bool:
        return bool(request.headers.get("Authorization") == f"Bearer {KEY}")

    def balance(request: httpx.Request) -> httpx.Response:
        if not good(request):
            return httpx.Response(401, json={"title": "Unauthorized"})
        return httpx.Response(200, json={"balance": w.balance})

    def list_volumes(request: httpx.Request) -> httpx.Response:
        if not good(request):
            return httpx.Response(401, json={})
        return httpx.Response(200, json={"networkVolumes": w.volumes})

    def create_volume(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        w.posts.append(body)
        new = {"id": "newvol1", "name": body["name"], "size": body["size"]}
        new["dataCenter"] = body["dataCenter"]
        w.volumes.append(new)
        return httpx.Response(201, json=new)

    def s3(dc: str, access: str, secret: str) -> FakeS3:
        w.s3_attempts.append(secret)
        return FakeS3(None if secret == w.s3_good_secret else "InvalidAccessKeyId")

    with respx.mock(assert_all_called=False) as router:
        router.get(f"{API}/billing/balance").mock(side_effect=balance)
        router.get(f"{API}/network-volumes").mock(side_effect=list_volumes)
        router.post(f"{API}/network-volumes").mock(side_effect=create_volume)
        router.get(f"{API}/catalog/gpus").mock(
            side_effect=lambda request: httpx.Response(200, json={"gpus": w.gpus})
        )
        w.router = router
        monkeypatch.setattr("chasm.compute.runpod.volume.make_s3_client", s3, raising=False)
        yield w


@pytest.fixture
def dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / ".env"
    monkeypatch.setenv("CHASM_ENV_FILE", str(path))
    return path


def wizard(text: str, *args: str) -> Any:
    return runner.invoke(app, ["runpod", "setup", "--no-open", *args], input=text)


def saved(path: Path) -> dict[str, str]:
    return dict(parse_env_text(path.read_text(encoding="utf-8"))[0]) if path.exists() else {}


def everything(result: Any) -> str:
    return str(result.output + result.stdout + result.stderr)


def assert_no_secrets(result: Any, *extra: str) -> None:
    text = everything(result)
    for canary in (*ALL_CANARIES, *extra):
        assert canary not in text


NL = "\n"
KEY_STEP = f"{KEY}{NL}y{NL}"  # type the api key, save it
VOLUME_STEP = f"y{NL}y{NL}"  # reuse the chasm volume, save volume + datacenter
S3_STEP = f"{S3_ACCESS}{NL}{S3_SECRET}{NL}y{NL}"  # S3 keys, save them
GPU_STEP = f"{NL}y{NL}"  # default GPUs, save
LIMIT_STEP = f"{NL}y{NL}"  # default hours, save
FIRST_TEST = f"y{NL}"  # show the first test
FULL = KEY_STEP + VOLUME_STEP + S3_STEP + GPU_STEP + LIMIT_STEP + FIRST_TEST
AFTER_KEY = FULL[len(KEY_STEP) :]
AFTER_VOLUME = FULL[len(KEY_STEP + VOLUME_STEP) :]


# ---- the whole path -----------------------------------------------------------------------------


def test_full_run_from_nothing_writes_everything_and_says_ready(
    world: World, dotenv: Path, tmp_path: Path
) -> None:
    (tmp_path / "data" / "drawings" / "2017").mkdir(parents=True)
    result = wizard(FULL)
    assert result.exit_code == 0, everything(result)
    assert saved(dotenv) == {
        "RUNPOD_API_KEY": KEY,
        "CHASM_RUNPOD_VOLUME_ID": VOLUME,
        "CHASM_RUNPOD_DATACENTER": "EU-RO-1",
        "CHASM_RUNPOD_S3_ACCESS_KEY": S3_ACCESS,
        "CHASM_RUNPOD_S3_SECRET_KEY": S3_SECRET,
        "CHASM_GPU_TYPES": "NVIDIA RTX A5000,NVIDIA A40",  # the two cheapest with >= 24 GB
        "CHASM_GPU_MAX_HOURS": "4",
    }
    out = result.stdout
    assert "Ready." in out
    assert (
        "chasm sam process-swpc data/drawings --remote --year 2017 --limit 3 --max-hours 1 "
        "--dry-run" in out.replace("\n", " ")
    )
    for name in NAMES:  # the summary names the settings, never the values
        assert name in out
    assert_no_secrets(result)
    assert not list(tmp_path.glob("*.part"))
    posts = [c for c in world.router.calls if c.request.method == "POST"]  # type: ignore[union-attr]
    assert posts == []  # nothing was created: the chasm volume was reused


def test_rerun_after_a_full_run_asks_nothing_and_changes_nothing(
    world: World, dotenv: Path
) -> None:
    wizard(FULL)
    before = dotenv.read_bytes()
    again = wizard("")  # no input at all: every step is satisfied
    assert again.exit_code == 0, everything(again)
    assert dotenv.read_bytes() == before
    assert_no_secrets(again)


def test_summary_when_nothing_is_written(world: World, dotenv: Path) -> None:
    wizard(FULL)
    again = wizard("")
    assert "Nothing new was written" in again.stdout


# ---- api key ------------------------------------------------------------------------------------


def test_a_rejected_key_is_reprompted_and_only_the_valid_one_is_saved(
    world: World, dotenv: Path
) -> None:
    result = wizard(f"{BAD_KEY}\n{KEY}\ny\n" + AFTER_KEY)
    assert result.exit_code == 0, everything(result)
    assert saved(dotenv)["RUNPOD_API_KEY"] == KEY
    assert "rejected that key" in result.stderr
    assert_no_secrets(result)
    assert BAD_KEY not in dotenv.read_text(encoding="utf-8")


def test_three_rejected_keys_stop_and_save_nothing(world: World, dotenv: Path) -> None:
    result = wizard(f"{BAD_KEY}\n{BAD_KEY}\n{BAD_KEY}\n")
    assert result.exit_code == 1
    assert not dotenv.exists()
    assert "Giving up" in result.stderr
    assert_no_secrets(result)


def test_empty_key_skips_and_stops(world: World, dotenv: Path) -> None:
    result = wizard("\n")
    assert result.exit_code == 1 and not dotenv.exists()


def test_declining_the_write_uses_the_key_for_this_run_only(world: World, dotenv: Path) -> None:
    result = wizard(f"{KEY}\nn\n" + AFTER_KEY)
    assert "RUNPOD_API_KEY" not in saved(dotenv)
    assert "this run only" in result.stdout
    assert result.exit_code == 0, everything(result)  # the key still worked for the rest of the run
    assert_no_secrets(result)


def test_a_key_saved_by_runpodctl_is_used_without_asking(
    world: World, dotenv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chasm.compute.runpod import config

    cli_config = tmp_path / "cli.toml"
    cli_config.write_text(f'apikey = "{KEY}"\n', encoding="utf-8")
    monkeypatch.setattr(config, "CLI_CONFIG_PATH", cli_config)
    result = wizard(AFTER_KEY)  # the same answers, minus the key and its confirm
    assert result.exit_code == 0, everything(result)
    assert "RUNPOD_API_KEY" not in saved(dotenv)
    assert_no_secrets(result)


def test_runpod_unreachable_stops_with_a_message(world: World, dotenv: Path) -> None:
    world.router.get(f"{API}/billing/balance").mock(  # type: ignore[union-attr]
        side_effect=httpx.ConnectError("down")
    )
    result = wizard(f"{KEY}\ny\n")
    assert result.exit_code == 1 and "Could not reach Runpod" in result.stderr


def test_the_browser_is_offered_and_opened(world: World, dotenv: Path) -> None:
    result = runner.invoke(app, ["runpod", "setup"], input=f"y\n{KEY}\nn\n")
    assert world.opened == ["https://console.runpod.io/user/settings"]
    assert "console.runpod.io/user/settings" in result.stdout
    assert_no_secrets(result)


def test_no_open_prints_the_url_and_never_opens(world: World, dotenv: Path) -> None:
    result = wizard(f"{KEY}\nn\n")
    assert world.opened == [] and "console.runpod.io/user/settings" in result.stdout


# ---- account credit -----------------------------------------------------------------------------


def test_credit_loop_rechecks_until_there_is_credit(world: World, dotenv: Path) -> None:
    world.balance = 0.0
    state = {"presses": 0}

    def balance(request: httpx.Request) -> httpx.Response:
        if request.headers.get("Authorization") != f"Bearer {KEY}":
            return httpx.Response(401, json={})
        state["presses"] += 1
        return httpx.Response(200, json={"balance": 3.0 if state["presses"] > 3 else 0.0})

    world.router.get(f"{API}/billing/balance").mock(side_effect=balance)  # type: ignore[union-attr]
    answers = f"{KEY}\ny\n" + "\n\n" + AFTER_KEY
    result = runner.invoke(app, ["runpod", "setup", "--no-open"], input=answers)
    assert result.exit_code == 0, everything(result)
    assert "no credit" in result.stdout
    assert "console.runpod.io/user/billing" in result.stdout


def test_credit_can_be_skipped(world: World, dotenv: Path) -> None:
    world.balance = 0.0
    result = wizard(f"{KEY}\ny\ns\n" + AFTER_KEY)
    assert "Skipped" in result.stdout
    assert result.exit_code == 1  # the account step stays unmet in the final check
    assert "Runpod account with credit" in result.stdout


# ---- volume -------------------------------------------------------------------------------------


def test_declining_the_volume_write_writes_nothing_for_it(world: World, dotenv: Path) -> None:
    answers = (
        f"{KEY}\ny\n" + "y\nn\n" + f"{S3_ACCESS}\n{S3_SECRET}\nn\n" + "\nn\n" + "\nn\n" + "n\n"
    )
    result = wizard(answers)
    assert saved(dotenv) == {"RUNPOD_API_KEY": KEY}
    assert "CHASM_GPU_TYPES" in result.stdout  # reported as used for this run only


def test_a_listed_volume_can_be_picked_by_number_when_there_is_no_chasm_volume(
    world: World, dotenv: Path
) -> None:
    world.volumes = [{"id": "other1", "name": "mine", "size": 20, "dataCenter": "EU-RO-1"}]
    world.s3_good_secret = S3_SECRET
    result = wizard(f"{KEY}\ny\n" + "1\ny\n" + AFTER_VOLUME)
    assert saved(dotenv)["CHASM_RUNPOD_VOLUME_ID"] == "other1"
    assert result.exit_code == 0, everything(result)


def test_volumes_without_s3_are_shown_but_not_offered(world: World, dotenv: Path) -> None:
    world.volumes = [
        {"id": "canada1", "name": "chasm", "size": 10, "dataCenter": "CA-MTL-1"},
        {"id": "ok1", "name": "other", "size": 10, "dataCenter": "EU-RO-1"},
    ]
    result = wizard(f"{KEY}\ny\n" + "1\ny\n" + AFTER_VOLUME)
    assert "no S3 API there" in result.stdout
    assert saved(dotenv)["CHASM_RUNPOD_VOLUME_ID"] == "ok1"


def test_bad_volume_choice_is_reprompted(world: World, dotenv: Path) -> None:
    world.volumes = [{"id": "ok1", "name": "other", "size": 10, "dataCenter": "EU-RO-1"}]
    result = wizard(f"{KEY}\ny\n" + "9\nabc\n1\ny\n" + AFTER_VOLUME)
    assert result.stderr.count("Enter a number from 1 to 1") == 2
    assert saved(dotenv)["CHASM_RUNPOD_VOLUME_ID"] == "ok1"


def test_volume_set_but_datacenter_missing_is_inferred(
    world: World, dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHASM_RUNPOD_VOLUME_ID", VOLUME)
    result = wizard(f"{KEY}\ny\n" + "y\n" + AFTER_VOLUME)
    assert saved(dotenv)["CHASM_RUNPOD_DATACENTER"] == "EU-RO-1"
    assert result.exit_code == 0, everything(result)


CREATE = "c\n"  # choose to create


def create_answers(name: str = "", size: str = "", dc: str = "", confirm: str = "y") -> str:
    return f"y\n{name}\n{size}\n{dc}\n{confirm}\n"  # "create now?", name, size, dc, spend OK


def test_create_flow_uses_the_audited_create_and_saves_the_new_volume(
    world: World, dotenv: Path, chasm_home: Path
) -> None:
    world.volumes = []
    answers = f"{KEY}\ny\n" + create_answers("scratch", "20", "") + "y\n"  # last y: save env
    result = wizard(answers + AFTER_VOLUME)
    assert result.exit_code == 0, everything(result)
    assert world.posts == [{"name": "scratch", "size": 20, "dataCenter": "EU-RO-1"}]
    assert saved(dotenv)["CHASM_RUNPOD_VOLUME_ID"] == "newvol1"
    assert "$1.40 a month" in result.stdout  # 20 GB x $0.07
    records = [
        json.loads(line)
        for f in (chasm_home / "state" / "audit").glob("*.jsonl")
        for line in f.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["phase"] for r in records] == ["pending", "created"]
    assert records[0]["command"] == "runpod volume create"


def test_create_flow_shows_live_gpu_availability_per_datacenter(world: World, dotenv: Path) -> None:
    world.volumes = []
    result = wizard(f"{KEY}\ny\n" + create_answers(confirm="n"))
    assert "NVIDIA RTX A4000" in result.stdout  # cheapest in stock in EU-RO-1
    assert "none right now" in result.stdout  # the other datacenters have no stock in the fake
    assert world.posts == [] and "Nothing was created" in result.stdout


def test_declining_the_purchase_creates_nothing(world: World, dotenv: Path) -> None:
    world.volumes = []
    result = wizard(f"{KEY}\ny\n" + create_answers(confirm="n"))
    assert world.posts == [] and result.exit_code == 1
    assert saved(dotenv) == {"RUNPOD_API_KEY": KEY}


def test_yes_never_skips_the_purchase_confirmation(world: World, dotenv: Path) -> None:
    world.volumes = []
    result = wizard(f"{KEY}\ny\nn\n", "--yes")  # --yes: defaults, but the spend is asked: "n"
    assert world.posts == [] and "Create volume 'chasm' (10 GB, EU-RO-1)?" in result.stdout


def test_killswitch_refuses_the_create_flow_like_the_command(
    world: World, dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHASM_GPU_DISABLE", "1")
    world.volumes = []
    result = wizard(f"{KEY}\ny\n")
    assert world.posts == [] and result.exit_code == 1
    assert "Creating volumes is disabled" in result.stderr


def test_create_failure_is_reported_and_nothing_is_saved(world: World, dotenv: Path) -> None:
    world.volumes = []
    world.router.post(f"{API}/network-volumes").respond(  # type: ignore[union-attr]
        400, json={"title": "Bad Request", "detail": "no capacity"}
    )
    result = wizard(f"{KEY}\ny\n" + create_answers())
    assert result.exit_code == 1 and "no capacity" in result.stderr
    assert "CHASM_RUNPOD_VOLUME_ID" not in saved(dotenv)


def test_bad_size_is_reprompted(world: World, dotenv: Path) -> None:
    world.volumes = []
    result = wizard(f"{KEY}\ny\n" + "y\n\nbig\n5\n10\n\nn\n")
    assert result.stderr.count("whole number from 10 to 4096") == 2


# ---- S3 keys ------------------------------------------------------------------------------------


def s3_flow(*pairs: tuple[str, str], tail: str = "") -> str:
    return "".join(f"{a}\n{s}\n" for a, s in pairs) + tail


def test_s3_keys_that_fail_three_times_abort_without_writing(world: World, dotenv: Path) -> None:
    bad = (BAD_ACCESS, BAD_SECRET)
    result = wizard(f"{KEY}\ny\ny\ny\n" + s3_flow(bad, bad, bad))
    assert result.exit_code == 1
    assert "CHASM_RUNPOD_S3_SECRET_KEY" not in saved(dotenv)
    assert world.s3_attempts == [BAD_SECRET] * 3
    assert "the volume rejected the S3 keys" in result.stderr
    assert "No working S3 keys" in result.stderr
    assert_no_secrets(result)


def test_s3_keys_valid_on_the_second_try_are_then_saved(world: World, dotenv: Path) -> None:
    bad = (BAD_ACCESS, BAD_SECRET)
    good = (S3_ACCESS, S3_SECRET)
    result = wizard(f"{KEY}\ny\ny\ny\n" + s3_flow(bad, good) + "y\n" + "\ny\n\ny\n")
    assert result.exit_code == 0, everything(result)
    values = saved(dotenv)
    assert values["CHASM_RUNPOD_S3_SECRET_KEY"] == S3_SECRET
    assert BAD_SECRET not in dotenv.read_text(encoding="utf-8")
    assert_no_secrets(result)


def test_s3_keys_of_the_wrong_shape_are_not_sent_to_the_volume(world: World, dotenv: Path) -> None:
    result = wizard(f"{KEY}\ny\ny\ny\n" + s3_flow((KEY, KEY), (BAD_ACCESS, BAD_KEY), (KEY, KEY)))
    assert world.s3_attempts == []  # shape check first: no S3 call at all
    assert "must start with user_" in result.stderr
    assert result.exit_code == 1
    assert_no_secrets(result)


def test_declining_to_save_valid_s3_keys_writes_nothing(world: World, dotenv: Path) -> None:
    result = wizard(f"{KEY}\ny\ny\ny\n" + s3_flow((S3_ACCESS, S3_SECRET)) + "n\n" + "\nn\n\nn\nn\n")
    assert "CHASM_RUNPOD_S3_ACCESS_KEY" not in saved(dotenv)
    assert "this run only" in result.stdout
    assert_no_secrets(result)


def test_empty_s3_input_gives_up_cleanly(world: World, dotenv: Path) -> None:
    result = wizard(f"{KEY}\ny\ny\ny\n\n")
    assert result.exit_code == 1 and "No working S3 keys" in result.stderr


def test_the_credentials_page_is_offered(world: World, dotenv: Path) -> None:
    result = runner.invoke(
        app, ["runpod", "setup"], input=f"y\n{KEY}\ny\n" + "y\ny\n" + "y\n" + s3_flow(("", ""))
    )
    assert "https://console.runpod.io/user/credentials" in world.opened
    assert_no_secrets(result)


# ---- GPU types ----------------------------------------------------------------------------------

KEYS_DONE = {
    "RUNPOD_API_KEY": KEY,
    "CHASM_RUNPOD_S3_ACCESS_KEY": S3_ACCESS,
    "CHASM_RUNPOD_S3_SECRET_KEY": S3_SECRET,
    "CHASM_RUNPOD_VOLUME_ID": VOLUME,
    "CHASM_RUNPOD_DATACENTER": "EU-RO-1",
}


@pytest.fixture
def keys_done(monkeypatch: pytest.MonkeyPatch, dotenv: Path) -> None:
    for name, value in KEYS_DONE.items():
        monkeypatch.setenv(name, value)


def test_gpu_table_hides_small_and_out_of_stock_gpus(
    world: World, dotenv: Path, keys_done: None
) -> None:
    result = wizard("\nn\n\nn\nn\n")
    out = result.stdout
    assert "NVIDIA A40" in out and "NVIDIA RTX A4000" in out
    assert "NVIDIA GONE" not in out
    assert out.index("NVIDIA RTX A4000") < out.index("NVIDIA A40") < out.index("NVIDIA H100")


def test_gpu_numbers_are_taken_in_the_order_given(
    world: World, dotenv: Path, keys_done: None
) -> None:
    wizard("3, 1\ny\n\ny\nn\n")
    assert saved(dotenv)["CHASM_GPU_TYPES"] == "NVIDIA A40,NVIDIA RTX A4000"


def test_bad_gpu_input_is_reprompted(world: World, dotenv: Path, keys_done: None) -> None:
    result = wizard("0\n9\nx\n1,1,2\ny\n\ny\nn\n")
    assert result.stderr.count("Enter numbers from 1 to 4") == 3
    assert saved(dotenv)["CHASM_GPU_TYPES"] == "NVIDIA RTX A4000,NVIDIA RTX A5000"


def test_default_gpus_fall_back_to_the_cheapest_two_when_none_is_big(
    world: World, dotenv: Path, keys_done: None
) -> None:
    world.gpus = [gpu("NVIDIA A", 16, 0.1), gpu("NVIDIA B", 20, 0.2), gpu("NVIDIA C", 16, 0.3)]
    wizard("\ny\n\ny\nn\n")
    assert saved(dotenv)["CHASM_GPU_TYPES"] == "NVIDIA A,NVIDIA B"


def test_no_gpu_in_stock_is_a_warning_not_a_stop(
    world: World, dotenv: Path, keys_done: None
) -> None:
    world.gpus = [gpu("NVIDIA A", 24, 0.1, {"EU-RO-1": "NONE"})]
    result = wizard("\ny\nn\n")
    assert "in stock in EU-RO-1 right now" in result.stderr
    assert "CHASM_GPU_TYPES" not in saved(dotenv)
    assert "CHASM_GPU_MAX_HOURS" in saved(dotenv)


def test_hostile_gpu_ids_cannot_inject_markup_or_escapes(
    world: World, dotenv: Path, keys_done: None
) -> None:
    world.gpus = [gpu("[/oops][bold red]X\x1b[2J", 24, 0.1)]
    result = wizard("\nn\n\nn\nn\n")
    assert "\x1b" not in everything(result)
    assert "[/oops]" in result.stdout  # shown literally, not interpreted as markup
    assert result.exception is None or isinstance(result.exception, SystemExit)


# ---- limits -------------------------------------------------------------------------------------


def test_limits_default_is_four_hours(world: World, dotenv: Path, keys_done: None) -> None:
    world.gpus = []
    wizard("\ny\nn\n")
    assert saved(dotenv)["CHASM_GPU_MAX_HOURS"] == "4"


def test_limits_accepts_a_custom_value_and_rejects_nonsense(
    world: World, dotenv: Path, keys_done: None
) -> None:
    world.gpus = []
    result = wizard("abc\n0\n-3\n2.5\ny\nn\n")
    assert saved(dotenv)["CHASM_GPU_MAX_HOURS"] == "2.5"
    assert result.stderr.count("above 0") == 3


# ---- --yes, no-input, json -------------------------------------------------------------------


def test_yes_accepts_defaults_but_still_asks_for_secrets_and_their_write(
    world: World, dotenv: Path
) -> None:
    # Prompts that remain under --yes: the key, its write, the S3 keys, their write.
    result = wizard(f"{KEY}\ny\n{S3_ACCESS}\n{S3_SECRET}\ny\n", "--yes")
    assert result.exit_code == 0, everything(result)
    values = saved(dotenv)
    assert values["CHASM_GPU_MAX_HOURS"] == "4" and values["CHASM_RUNPOD_VOLUME_ID"] == VOLUME
    assert values["CHASM_GPU_TYPES"] == "NVIDIA RTX A5000,NVIDIA A40"
    assert "(--yes)" in result.stdout
    assert_no_secrets(result)


def test_yes_cannot_supply_secrets_when_input_ends(world: World, dotenv: Path) -> None:
    result = wizard("", "--yes")  # nobody answers the hidden prompt
    assert result.exit_code != 0 and not dotenv.exists()


def test_yes_replaces_a_non_secret_value_but_never_a_secret(
    world: World, dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv.write_text(
        "CHASM_GPU_MAX_HOURS=9\nCHASM_RUNPOD_S3_SECRET_KEY=rps_OLDVALUE0123456789abcd\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RUNPOD_API_KEY", KEY)
    wizard(f"{S3_ACCESS}\n{S3_SECRET}\nn\nn\n", "--yes")  # decline the secret replacement
    values = saved(dotenv)
    assert values["CHASM_GPU_MAX_HOURS"] == "9"  # already set: the limits step is satisfied
    assert values["CHASM_RUNPOD_S3_SECRET_KEY"] == "rps_OLDVALUE0123456789abcd"


def test_a_secret_replacement_is_asked_with_default_no(
    world: World, dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv.write_text("CHASM_RUNPOD_S3_SECRET_KEY=rps_OLDVALUE0123456789abcd\n", encoding="utf-8")
    monkeypatch.setenv("RUNPOD_API_KEY", KEY)
    # Enter = default no (keep the old secret), then y = write the new access key
    result = wizard(VOLUME_STEP + f"{S3_ACCESS}{NL}{S3_SECRET}{NL}{NL}y{NL}")
    assert "already set to a different value" in result.stdout
    assert saved(dotenv)["CHASM_RUNPOD_S3_SECRET_KEY"] == "rps_OLDVALUE0123456789abcd"
    assert saved(dotenv)["CHASM_RUNPOD_S3_ACCESS_KEY"] == S3_ACCESS


def test_no_input_flag_never_prompts_and_stays_read_only(world: World, dotenv: Path) -> None:
    result = runner.invoke(app, ["runpod", "setup", "--no-input"], input="should-not-be-read\n")
    assert result.exit_code == 1 and not dotenv.exists()
    assert "Next:" in result.stdout and world.opened == []


def test_chasm_no_input_env_never_prompts(
    world: World, dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHASM_NO_INPUT", "1")
    result = runner.invoke(app, ["runpod", "setup"], input="x\n")
    assert result.exit_code == 1 and "Next:" in result.stdout


def test_json_never_prompts_even_in_a_terminal(world: World, dotenv: Path) -> None:
    result = runner.invoke(app, ["runpod", "setup", "--json"], input=f"{KEY}\n")
    body = json.loads(result.stdout)
    assert result.exit_code == 1 and body["data"]["interactive"] is False
    unmet = [s for s in body["data"]["steps"] if s["status"] != "ok"]
    assert unmet and all(s["requires"] in ("human", "chasm") for s in unmet)
    assert not dotenv.exists() and world.opened == []


def test_without_a_terminal_it_is_the_old_checklist(
    world: World, dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("chasm.ui.is_interactive", lambda: False)
    result = runner.invoke(app, ["runpod", "setup"], input=f"{KEY}\n")
    assert result.exit_code == 1 and "Next:" in result.stdout
    assert not dotenv.exists()


# ---- git safety ---------------------------------------------------------------------------------


def test_secrets_are_not_written_when_the_env_file_is_not_ignored_and_the_user_declines(
    world: World, dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("chasm.envfile.git_ignore_state", lambda path: "not_ignored")
    monkeypatch.setattr(
        "chasm.commands.runpod_session.git_ignore_state", lambda path: "not_ignored"
    )
    result = wizard(f"{KEY}\ny\nn\n")  # save the key? y. add to .gitignore? n.
    assert not dotenv.exists()
    assert "Not writing secrets" in result.stderr
    assert_no_secrets(result)


def test_the_wizard_offers_to_add_the_env_file_to_gitignore(
    world: World, dotenv: Path, tmp_path: Path
) -> None:
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("git not installed")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    result = wizard(f"{KEY}\ny\ny\n")  # key, save, add to .gitignore
    assert (tmp_path / ".gitignore").read_text(encoding="utf-8").strip() == "/.env"
    assert saved(dotenv)["RUNPOD_API_KEY"] == KEY
    assert "RUNPOD_API_KEY" in result.stdout
    assert_no_secrets(result)


# ---- Ctrl+C and consistency -----------------------------------------------------------------


def test_ctrl_c_leaves_a_consistent_env_file(
    world: World, dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = runpod_wizard.Wizard.step_gpu_types

    def interrupted(self: runpod_wizard.Wizard) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(runpod_wizard.Wizard, "step_gpu_types", interrupted)
    result = wizard(FULL)
    assert result.exit_code == 130
    assert "Stopped" in result.stderr
    values = saved(dotenv)
    assert set(values) == set(NAMES) - {"CHASM_GPU_TYPES", "CHASM_GPU_MAX_HOURS"}
    assert values["RUNPOD_API_KEY"] == KEY
    assert not (dotenv.parent / ".env.part").exists()
    monkeypatch.setattr(runpod_wizard.Wizard, "step_gpu_types", real)
    resumed = wizard("\ny\n\ny\ny\n")  # re-run finishes the rest
    assert resumed.exit_code == 0, everything(resumed)
    assert set(saved(dotenv)) == set(NAMES)


def test_end_of_input_mid_run_is_a_clean_stop(world: World, dotenv: Path) -> None:
    result = wizard(f"{KEY}\ny\ny\n")  # then the input ends at the next question
    assert result.exit_code == 130 and "Stopped" in result.stderr, everything(result)
    assert saved(dotenv)["RUNPOD_API_KEY"] == KEY  # the finished step stayed saved


def test_every_prompt_text_names_settings_never_values(world: World, dotenv: Path) -> None:
    result = wizard(FULL)
    prompts = [line for line in result.stdout.splitlines() if "?" in line or "Write" in line]
    assert prompts
    for line in prompts:
        for canary in ALL_CANARIES:
            assert canary not in line


# ---- pure helpers -------------------------------------------------------------------------------


def offer(id_: str, mem: int, price: float | None, dcs: dict[str, str]) -> GpuOffer:
    return GpuOffer(id=id_, name=id_, memory_gb=mem, price=price, datacenters=dcs)


def test_parse_selection() -> None:
    assert runpod_wizard.parse_selection("1, 3 2", 3) == [1, 3, 2]
    assert runpod_wizard.parse_selection("2,2", 3) == [2]
    for bad in ("", "0", "4", "a", "1,x", "-1", "1.5"):
        assert runpod_wizard.parse_selection(bad, 3) is None


def test_default_gpu_picks() -> None:
    rows = [offer("a", 16, 0.1, {}), offer("b", 24, 0.2, {}), offer("c", 48, 0.3, {})]
    assert runpod_wizard.default_gpu_picks(rows) == [2, 3]
    assert runpod_wizard.default_gpu_picks(rows[:1]) == [1]
    assert runpod_wizard.default_gpu_picks([]) == []


def test_datacenter_stock_picks_the_cheapest_rentable_gpu() -> None:
    offers = [
        offer("cheap-but-gone", 24, 0.1, {"EU-RO-1": "NONE"}),
        offer("tiny", 8, 0.05, {"EU-RO-1": "HIGH"}),
        offer("ok", 24, 0.4, {"EU-RO-1": "LOW"}),
        offer("free", 24, 0.0, {"EU-RO-1": "HIGH"}),
        offer("unpriced", 24, None, {"EU-RO-1": "HIGH"}),
    ]
    found = runpod_wizard.datacenter_stock(offers, ["EU-RO-1", "US-KS-2"])
    assert found["EU-RO-1"] is not None and found["EU-RO-1"].id == "ok"
    assert found["US-KS-2"] is None


def test_first_test_command_uses_the_first_year_found(tmp_path: Path) -> None:
    assert runpod_wizard.first_test_command(tmp_path / "nope") is None
    for year in ("2018", "2017", "notayear"):
        (tmp_path / year).mkdir()
    assert runpod_wizard.first_test_command(tmp_path) == (
        "chasm sam process-swpc data/drawings --remote --year 2017 --limit 3 --max-hours 1 "
        "--dry-run"
    )


def test_an_exception_that_echoes_the_keys_is_never_printed(
    world: World, dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def leaky(dc: str, access: str, secret: str) -> FakeS3:
        raise RuntimeError(f"connect failed for {access}:{secret}")

    monkeypatch.setattr("chasm.compute.runpod.volume.make_s3_client", leaky, raising=False)
    pair = (S3_ACCESS, S3_SECRET)
    result = wizard(KEY_STEP + VOLUME_STEP + s3_flow(pair, pair, pair))
    assert result.exit_code == 1
    assert "CHASM_RUNPOD_S3_SECRET_KEY" not in saved(dotenv)
    assert_no_secrets(result)
    assert S3_SECRET not in everything(result)


def test_a_failing_env_write_is_reported_without_the_value(
    world: World, dotenv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    def boom(src: object, dst: object) -> None:
        raise PermissionError(f"denied {KEY}")

    monkeypatch.setattr(os, "replace", boom)
    result = wizard(KEY_STEP)
    assert "Could not write .env" in result.stderr
    assert not dotenv.exists()
    assert_no_secrets(result)
