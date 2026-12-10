"""The Runpod first-time setup, defined once as data.

Everything a person or an agent is told about setting up Runpod comes from `STEPS`: the
`chasm runpod setup` checklist, its `--json`, `docs/runpod-setup.md` and the agent rules in
`skills/chasm/SKILL.md` all render from this list. Checks are read-only: they look at the
environment and ask Runpod questions, they never create, change or store anything, and no
status text ever contains a secret. The `interactive` text of each step says what the wizard
(`chasm runpod setup` in a terminal) does for it; the wizard itself lives in `setup/wizard.py`.
"""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from chasm.compute.base import ComputeError
from chasm.secrets import register_secret

API_BASE = "https://api.runpod.io/v2"
CONSOLE_CREDENTIALS_URL = "https://console.runpod.io/user/credentials"
CONSOLE_SETTINGS_URL = "https://console.runpod.io/user/settings"
CONSOLE_BILLING_URL = "https://console.runpod.io/user/billing"
DEFAULT_DATACENTER = "EU-RO-1"
DEFAULT_VOLUME_NAME = "chasm"
VOLUME_GB = 10
TIMEOUT = httpx.Timeout(20.0)

# Fallback copy of the S3-capable datacenters (https://docs.runpod.io/storage/s3-api), used only
# if chasm.compute.runpod.config does not provide them.
_FALLBACK_S3_DATACENTERS = frozenset(
    {
        "EU-CZ-1",
        "EU-RO-1",
        "EUR-IS-1",
        "EUR-NO-1",
        "US-CA-2",
        "US-GA-2",
        "US-IL-1",
        "US-KS-2",
        "US-MD-1",
        "US-MO-1",
        "US-MO-2",
        "US-NC-1",
        "US-NC-2",
        "US-NE-1",
        "US-WA-1",
    }
)

ENV_API_KEY = "RUNPOD_API_KEY"
ENV_VOLUME_ID = "CHASM_RUNPOD_VOLUME_ID"
ENV_DATACENTER = "CHASM_RUNPOD_DATACENTER"
ENV_S3_ACCESS_KEY = "CHASM_RUNPOD_S3_ACCESS_KEY"
ENV_S3_SECRET_KEY = "CHASM_RUNPOD_S3_SECRET_KEY"
ENV_GPU_TYPES = "CHASM_GPU_TYPES"
ENV_MAX_HOURS = "CHASM_GPU_MAX_HOURS"

State = Literal["ok", "missing", "blocked"]
Requires = Literal["human", "chasm"]


def s3_datacenters() -> frozenset[str]:
    try:
        from chasm.compute.runpod.config import S3_DATACENTERS
    except ImportError:
        return _FALLBACK_S3_DATACENTERS
    return frozenset(S3_DATACENTERS)


@dataclass(frozen=True)
class Status:
    state: State
    detail: str = ""  # one line, never a secret


def ok(detail: str = "") -> Status:
    return Status("ok", detail)


def missing(detail: str) -> Status:
    return Status("missing", detail)


@dataclass
class Context:
    """What the checks look at. Tests replace `http` and `s3_factory`."""

    env: Mapping[str, str] = field(default_factory=lambda: os.environ)
    http: httpx.Client | None = None
    s3_factory: Callable[[str, str, str], Any] | None = None
    api_key_loader: Callable[[], str] | None = None
    _cache: dict[str, Any] = field(default_factory=dict)

    def value(self, name: str) -> str:
        return self.env.get(name, "").strip()

    def client(self) -> httpx.Client:
        if self.http is None:
            self.http = httpx.Client(timeout=TIMEOUT, headers={"User-Agent": "chasm"})
        return self.http

    def api_key(self) -> str | None:
        """The API key (env var, else runpodctl's saved one), or None. Registered for redaction."""
        if "key" not in self._cache:
            key: str | None
            try:
                if self.api_key_loader is not None:
                    key = self.api_key_loader()
                else:
                    from chasm.compute.runpod.config import load_api_key

                    key = load_api_key(self.env)
            except ComputeError:
                key = None
            register_secret(key)
            self._cache["key"] = key
        key = self._cache["key"]
        return key if isinstance(key, str) else None

    def get(self, path: str, params: Mapping[str, Any] | None = None) -> httpx.Response:
        """GET a Runpod v2 path with the key. Raises ComputeError if Runpod is unreachable."""
        key = self.api_key()
        if key is None:
            raise ComputeError("no API key")
        try:
            return self.client().get(
                f"{API_BASE}{path}",
                params=params,
                headers={"Authorization": f"Bearer {key}"},
            )
        except httpx.HTTPError as exc:
            raise ComputeError(f"could not reach Runpod ({type(exc).__name__})") from None

    # ---- shared, cached lookups so two steps cost one request ----------------------------

    def balance(self) -> tuple[Literal["no_key", "rejected", "unreachable", "ok"], float | None]:
        if "balance" not in self._cache:
            self._cache["balance"] = self._fetch_balance()
        result: tuple[Literal["no_key", "rejected", "unreachable", "ok"], float | None] = (
            self._cache["balance"]
        )
        return result

    def _fetch_balance(
        self,
    ) -> tuple[Literal["no_key", "rejected", "unreachable", "ok"], float | None]:
        if self.api_key() is None:
            return "no_key", None
        try:
            resp = self.get("/billing/balance")
        except ComputeError:
            return "unreachable", None
        if resp.status_code in (401, 403):
            return "rejected", None
        if resp.status_code != 200:
            return "unreachable", None
        try:
            body = resp.json()
        except ValueError:
            return "ok", None
        return "ok", _find_balance(body)

    def volumes(self) -> list[dict[str, Any]] | None:
        """The account's network volumes, or None if they could not be listed."""
        if "volumes" not in self._cache:
            self._cache["volumes"] = self._fetch_volumes()
        volumes: list[dict[str, Any]] | None = self._cache["volumes"]
        return volumes

    def _fetch_volumes(self) -> list[dict[str, Any]] | None:
        found: list[dict[str, Any]] = []
        cursor: str | None = None
        try:
            for _ in range(20):
                resp = self.get("/network-volumes", {"cursor": cursor} if cursor else None)
                if resp.status_code != 200:
                    return None
                body = resp.json()
                found.extend(v for v in body.get("networkVolumes", []) if isinstance(v, dict))
                page = body.get("pagination") or {}
                cursor = page.get("nextCursor")
                if not page.get("hasNextPage") or not cursor:
                    break
        except (ComputeError, ValueError, AttributeError):
            return None
        return found


def _find_balance(body: object) -> float | None:
    if isinstance(body, (int, float)) and not isinstance(body, bool):
        return float(body)
    if isinstance(body, dict):
        for key in ("balance", "clientBalance", "creditBalance", "currentBalance", "credit"):
            value = body.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
    return None


# ---- the checks -----------------------------------------------------------------------------


def check_account(ctx: Context) -> Status:
    state, balance = ctx.balance()
    if state == "no_key":
        return missing("cannot tell yet: no API key (create the account and key first)")
    if state == "rejected":
        return missing("Runpod rejected the API key, so the account could not be checked")
    if state == "unreachable":
        return missing("could not reach Runpod to check the account")
    if balance is None:
        return ok("account reachable (credit balance not shown by the API)")
    if balance <= 0:
        return missing(f"credit balance is ${balance:.2f}: add credit")
    return ok(f"credit balance ${balance:.2f}")


def check_api_key(ctx: Context) -> Status:
    state, _ = ctx.balance()
    if state == "no_key":
        return missing(f"{ENV_API_KEY} is not set (and runpodctl has no saved key)")
    if state == "rejected":
        return missing("Runpod rejected the API key (wrong, deleted or read-only)")
    if state == "unreachable":
        return missing("could not reach Runpod to verify the key")
    return ok("key accepted by Runpod")


def check_s3_keys(ctx: Context) -> Status:
    access, secret = ctx.value(ENV_S3_ACCESS_KEY), ctx.value(ENV_S3_SECRET_KEY)
    problems: list[str] = []
    if not access:
        problems.append(f"{ENV_S3_ACCESS_KEY} is not set")
    elif not access.startswith("user_"):
        problems.append(f"{ENV_S3_ACCESS_KEY} should start with user_ (it is your Runpod user id)")
    if not secret:
        problems.append(f"{ENV_S3_SECRET_KEY} is not set")
    elif not secret.startswith("rps_"):
        problems.append(
            f"{ENV_S3_SECRET_KEY} should start with rps_ (the S3 secret, not the API key)"
        )
    if problems:
        return missing("; ".join(problems))
    return ok("both set and the right shape (not yet tested against the volume)")


def check_volume(ctx: Context) -> Status:
    volume_id = ctx.value(ENV_VOLUME_ID)
    if not volume_id:
        return missing(f"{ENV_VOLUME_ID} is not set")
    volumes = ctx.volumes()
    if volumes is None:
        return missing("could not list your network volumes")
    if not any(str(v.get("id")) == volume_id for v in volumes):
        return missing(f"no network volume with id {volume_id} on this account")
    return ok(f"volume {volume_id} exists")


def _volume_datacenter(ctx: Context) -> str | None:
    for v in ctx.volumes() or []:
        if str(v.get("id")) == ctx.value(ENV_VOLUME_ID):
            dc = v.get("dataCenter")
            return str(dc) if dc else None
    return None


def check_datacenter(ctx: Context) -> Status:
    configured = ctx.value(ENV_DATACENTER)
    if not configured:
        return missing(f"{ENV_DATACENTER} is not set")
    actual = _volume_datacenter(ctx)
    if actual and actual.upper() != configured.upper():
        return missing(f"{ENV_DATACENTER}={configured} but the volume is in {actual}")
    if configured.upper() not in s3_datacenters():
        return missing(f"{configured} has no S3 API, so chasm cannot upload to or read from it")
    return ok(f"{configured} (S3 API available)")


def check_s3_access(ctx: Context) -> Status:
    access, secret = ctx.value(ENV_S3_ACCESS_KEY), ctx.value(ENV_S3_SECRET_KEY)
    volume_id, datacenter = ctx.value(ENV_VOLUME_ID), ctx.value(ENV_DATACENTER)
    try:
        factory = ctx.s3_factory
        if factory is None:
            from chasm.compute.runpod.volume import make_s3_client

            factory = make_s3_client
    except ImportError:
        return missing("the S3 client is not installed: run `uv sync --extra gpu`")
    try:
        client = factory(datacenter, access, secret)
        client.list_objects_v2(Bucket=volume_id, MaxKeys=1)
    except Exception as exc:  # boto raises many types; the message is built without secrets
        return missing(_s3_problem(exc))
    return ok("listed the volume with these S3 keys")


def _s3_problem(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    code = ""
    if isinstance(response, dict):
        code = str(response.get("Error", {}).get("Code", ""))
    if code in {"InvalidAccessKeyId", "SignatureDoesNotMatch", "AccessDenied", "403", "Forbidden"}:
        return "the volume rejected the S3 keys (wrong pair, or created for another account)"
    if code == "NoSuchBucket":
        return "the S3 endpoint does not know this volume id (check id and datacenter)"
    if code:
        return f"S3 error {code}"
    return f"could not reach the S3 endpoint ({type(exc).__name__})"


def check_gpu_types(ctx: Context) -> Status:
    if ctx.value(ENV_GPU_TYPES):
        return ok(f"{ENV_GPU_TYPES} is set")
    return missing(f"{ENV_GPU_TYPES} not set (pass --gpu each time instead)")


def check_limits(ctx: Context) -> Status:
    raw = ctx.value(ENV_MAX_HOURS)
    if not raw:
        return missing(f"{ENV_MAX_HOURS} not set (pass --max-hours each time instead)")
    try:
        hours = float(raw)
    except ValueError:
        return missing(f"{ENV_MAX_HOURS} is not a number")
    if hours <= 0:
        return missing(f"{ENV_MAX_HOURS} must be above 0")
    return ok(f"{ENV_MAX_HOURS}={hours:g}")


# ---- the steps ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    id: str
    title: str
    requires: Requires  # who has to do it when it is unmet: a person (console), or chasm
    instructions: str
    check: Callable[[Context], Status]
    fix_command: str | None = None
    cost_note: str | None = None
    required: bool = True  # False: nice to have, does not block `ready`
    interactive: str = ""  # what the terminal wizard does for this step (docs only)
    needs: tuple[str, ...] = ()  # earlier steps that must pass before this one can be checked


STEPS: tuple[Step, ...] = (
    Step(
        id="account",
        title="Runpod account with credit",
        requires="human",
        instructions=(
            f"1. Sign up at https://www.runpod.io and verify your email.\n"
            f"2. Add credit at {CONSOLE_BILLING_URL}. $10 is plenty for several SAM test runs; "
            "Runpod bills by the second and only for what is running or stored."
        ),
        check=check_account,
        interactive=(
            "checks your balance; with no credit it opens the billing page (a few dollars is "
            "enough) and waits for you to press Enter, then checks again. You can skip it."
        ),
        cost_note="Credit is prepaid: you cannot be billed past what you add.",
    ),
    Step(
        id="api_key",
        title="Runpod API key",
        requires="human",
        instructions=(
            f"1. Open {CONSOLE_SETTINGS_URL} and create an API key under API Keys "
            "(Restricted or Read/Write; chasm needs to manage pods and volumes).\n"
            f"2. Put it in your shell or in a git-ignored .env file as {ENV_API_KEY}=..., or let "
            "`chasm runpod setup` do it in a terminal (it asks for the key with hidden input and "
            "writes it to ./.env only after you confirm). "
            "A key saved by `runpodctl doctor` also works."
        ),
        check=check_api_key,
        interactive=(
            "offers to open the Runpod settings page, asks for the key with hidden input, "
            "checks it with Runpod before saving anything, then asks before writing "
            f"{ENV_API_KEY} to ./.env. A key that `runpodctl` already saved is used as it is."
        ),
    ),
    Step(
        id="s3_keys",
        title="S3 API keys for the volume",
        requires="human",
        instructions=(
            f"1. Open {CONSOLE_CREDENTIALS_URL}, go to the S3 API keys tab and choose Create.\n"
            f"2. The access key shown (user_...) is {ENV_S3_ACCESS_KEY}; the secret (rps_...) "
            f"is {ENV_S3_SECRET_KEY}. The secret is shown once: copy it straight into your "
            ".env or shell, or paste it into `chasm runpod setup` in a terminal (hidden input).\n"
            f"These are not {ENV_API_KEY}. Never paste any of them into a chat or an issue."
        ),
        check=check_s3_keys,
        interactive=(
            "explains that these keys can only be created in the console, offers to open the "
            "page, asks for both with hidden input, checks their shape, then really tests them "
            "by listing your volume (three tries). Only after that works does it ask before "
            f"writing {ENV_S3_ACCESS_KEY} and {ENV_S3_SECRET_KEY} to ./.env."
        ),
    ),
    Step(
        id="volume",
        title="A network volume to hold data and results",
        requires="chasm",
        instructions=(
            f"Create a {VOLUME_GB} GB network volume in {DEFAULT_DATACENTER} (this spends money "
            "every month it exists, so chasm asks you to confirm), then set "
            f"{ENV_VOLUME_ID} to the id it prints."
        ),
        check=check_volume,
        interactive=(
            "lists your volumes and marks the ones chasm can use (S3 API). A volume named "
            f"`{DEFAULT_VOLUME_NAME}` is offered as the default; otherwise you pick one or "
            "create one (name, size, a datacenter with S3 and live GPU availability, the cost "
            "estimate, a confirmation, then the same audited create as `chasm runpod volume "
            f"create`, which the killswitch can block). Asks before writing {ENV_VOLUME_ID} and "
            f"{ENV_DATACENTER} to ./.env."
        ),
        fix_command=(
            f"chasm runpod volume create --name {DEFAULT_VOLUME_NAME} --size {VOLUME_GB} "
            f"--datacenter {DEFAULT_DATACENTER}"
        ),
        cost_note=(
            f"About $0.07 per GB-month, so roughly ${0.07 * VOLUME_GB:.2f} a month for "
            f"{VOLUME_GB} GB (an estimate: check the console for current prices). "
            "It keeps billing until you delete the volume."
        ),
        needs=("api_key",),
    ),
    Step(
        id="datacenter",
        title="Datacenter with an S3 API",
        requires="chasm",
        instructions=(
            f"Set {ENV_DATACENTER} to the datacenter the volume lives in "
            f"(for example {DEFAULT_DATACENTER}). Only datacenters with Runpod's S3 API work: "
            "chasm uploads data and reads results through it."
        ),
        check=check_datacenter,
        interactive="set together with the volume (it is the volume's datacenter).",
        needs=("volume",),
    ),
    Step(
        id="s3_access",
        title="S3 keys work on the volume",
        requires="chasm",
        instructions=(
            "chasm lists the volume with your S3 keys. If it is rejected, create a fresh S3 key "
            "pair in the console and update your .env: the access key must belong to the same "
            "account as the volume."
        ),
        check=check_s3_access,
        interactive="this is the real test run on the S3 keys you type in (see s3_keys).",
        needs=("s3_keys", "volume", "datacenter"),
    ),
    Step(
        id="gpu_types",
        title="Default GPU types (optional)",
        requires="human",
        instructions=(
            f"Set {ENV_GPU_TYPES} to a comma-separated list of GPU ids, cheapest first, so you "
            "do not have to pass --gpu every time. Run `chasm runpod gpus` to see what is "
            "available right now."
        ),
        check=check_gpu_types,
        interactive=(
            "shows the GPUs in stock in your volume's datacenter (cheapest first, 16 GB or "
            "more) as a numbered table; you pick by numbers (default: the two cheapest with "
            f"24 GB or more). Writes {ENV_GPU_TYPES}."
        ),
        required=False,
    ),
    Step(
        id="limits",
        title="Spending limit per job (optional)",
        requires="human",
        instructions=(
            f"Set {ENV_MAX_HOURS} (for example 2) so every job is stopped after that many hours "
            "even if something hangs. Or pass --max-hours on each run."
        ),
        check=check_limits,
        interactive=f"asks for a default maximum number of hours (4) and writes {ENV_MAX_HOURS}.",
        required=False,
    ),
)

STEP_IDS = tuple(s.id for s in STEPS)


@dataclass(frozen=True)
class Result:
    step: Step
    status: Status


def run_checks(ctx: Context) -> list[Result]:
    """Check every step in order. A step whose prerequisites are unmet is `blocked`, unchecked."""
    results: list[Result] = []
    state: dict[str, State] = {}
    for step in STEPS:
        unmet = [n for n in step.needs if state.get(n) != "ok"]
        status = Status("blocked", f"waiting for: {', '.join(unmet)}") if unmet else step.check(ctx)
        state[step.id] = status.state
        results.append(Result(step, status))
    return results


def is_ready(results: list[Result]) -> bool:
    return all(r.status.state == "ok" for r in results if r.step.required)


def first_unmet(results: list[Result]) -> Result | None:
    """The first required step that is not ok (the one to work on next)."""
    return next((r for r in results if r.step.required and r.status.state != "ok"), None)


def env_block(ctx: Context) -> str:
    """A ready-to-paste `.env`: real values for the non-secret settings, placeholders for keys."""
    volume_id = ctx.value(ENV_VOLUME_ID)
    datacenter = ctx.value(ENV_DATACENTER)
    if not volume_id:
        named = [v for v in ctx.volumes() or [] if v.get("name") == DEFAULT_VOLUME_NAME]
        if len(named) == 1:
            volume_id = str(named[0].get("id", ""))
            datacenter = datacenter or str(named[0].get("dataCenter", ""))
    lines = [
        "# chasm / Runpod settings (this file is git-ignored; never commit it)",
        f"{ENV_API_KEY}=<paste from the console>",
        f"{ENV_S3_ACCESS_KEY}=<paste from the console>",
        f"{ENV_S3_SECRET_KEY}=<paste from the console>",
        f"{ENV_VOLUME_ID}={volume_id or '<volume id from `chasm runpod volume create`>'}",
        f"{ENV_DATACENTER}={datacenter or DEFAULT_DATACENTER}",
    ]
    return "\n".join(lines) + "\n"
