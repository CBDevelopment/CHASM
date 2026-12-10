"""The interactive `chasm runpod setup` wizard: it does each unmet step with the user.

It runs only in a terminal (the command decides). Order: api_key, account, volume (and its
datacenter), s3_keys (and the real access test), gpu_types, limits, then a summary. Every step
first checks whether it is already fine and skips if so, and saves only after its own success, so
Ctrl+C anywhere leaves a consistent `.env` and the wizard can simply be run again.

Money: creating a volume goes through `create_volume_audited` (the same function as
`chasm runpod volume create`: killswitch, audit record) and is confirmed even under `--yes`.
Secrets: hidden prompts, validated for real before they are saved; see `runpod_session`.
"""

import webbrowser
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import typer
from rich.console import Console
from rich.table import Table

from chasm.commands.runpod_session import Session
from chasm.commands.runpod_volume import create_volume_audited, ensure_creation_allowed
from chasm.compute.base import ComputeError
from chasm.sam.years import available_years
from chasm.secrets import register_secret
from chasm.setup import steps
from chasm.setup.steps import Context
from chasm.ui import error, safe_text, warn

if TYPE_CHECKING:
    from chasm.compute.runpod.api import GpuOffer, RunpodApi

MIN_VOLUME_GB = 10
MAX_VOLUME_GB = 4096
PRICE_PER_GB_MONTH = 0.07
DEFAULT_HOURS = 4.0
MIN_GPU_GB = 16
PREFERRED_GPU_GB = 24
KEY_TRIES = 3
FIRST_TEST = (
    "chasm sam process-swpc data/drawings --remote --year {year} --limit 3 --max-hours 1 --dry-run"
)


# ---- pure helpers (tested directly) -----------------------------------------------------------


def in_stock(offer: "GpuOffer", datacenter: str) -> bool:
    """Priced, a real GPU id, and available in `datacenter` right now."""
    where = offer.datacenters.get(datacenter, "")
    return bool(
        offer.price and offer.price > 0 and offer.id != "unknown" and where not in ("", "NONE")
    )


def datacenter_stock(
    offers: Sequence["GpuOffer"], datacenters: Sequence[str]
) -> dict[str, "GpuOffer | None"]:
    """For each datacenter, the cheapest GPU in stock there (None if nothing is)."""
    found: dict[str, GpuOffer | None] = {}
    for dc in datacenters:
        stocked = [o for o in offers if o.memory_gb >= MIN_GPU_GB and in_stock(o, dc)]
        found[dc] = min(stocked, key=lambda o: (o.price or 0.0, o.id)) if stocked else None
    return found


def default_gpu_picks(rows: Sequence["GpuOffer"]) -> list[int]:
    """1-based row numbers: the two cheapest with >= 24 GB, else the two cheapest overall."""
    big = [i for i, o in enumerate(rows, 1) if o.memory_gb >= PREFERRED_GPU_GB]
    return (big or list(range(1, len(rows) + 1)))[:2]


def parse_selection(text: str, count: int) -> list[int] | None:
    """`'1, 3 2'` -> `[1, 3, 2]` (order kept, duplicates dropped); None if anything is invalid."""
    picks: list[int] = []
    for token in text.replace(",", " ").split():
        if not token.isdigit() or not 1 <= int(token) <= count:
            return None
        if int(token) not in picks:
            picks.append(int(token))
    return picks or None


def first_test_command(drawings: Path) -> str | None:
    years = available_years(drawings)
    return FIRST_TEST.format(year=years[0]) if years else None


# ---- the wizard ---------------------------------------------------------------------------------


class Wizard:
    def __init__(
        self,
        env_path: Path,
        con: Console,
        *,
        yes: bool = False,
        open_urls: bool = True,
        opener: Callable[[str], bool] = webbrowser.open,
        s3_factory: Callable[[str, str, str], Any] | None = None,
        api_factory: Callable[[], "RunpodApi"] | None = None,
        drawings: Path = Path("data/drawings"),
    ) -> None:
        self.s = Session(env_path, con, yes=yes, open_urls=open_urls, opener=opener)
        self.s3_factory = s3_factory
        self.api_factory = api_factory or self._default_api
        self.drawings = drawings
        self.http = httpx.Client(timeout=steps.TIMEOUT, headers={"User-Agent": "chasm"})

    # -- plumbing --

    @staticmethod
    def _default_api() -> "RunpodApi":
        from chasm.compute.runpod.api import RunpodApi, make_client
        from chasm.compute.runpod.config import load_api_key

        return RunpodApi(load_api_key(), client=make_client())

    def ctx(self) -> Context:
        """A fresh look at the world (new values from `.env` and Runpod are seen)."""
        return Context(http=self.http, s3_factory=self.s3_factory)

    def run(self) -> int:
        """Run every step. Exit code: 0 ready, 1 something still unmet, 130 Ctrl+C."""
        try:
            return self._run()
        except (KeyboardInterrupt, typer.Abort):
            error(
                "\nStopped. Everything saved so far is kept; run `chasm runpod setup` to continue."
            )
            return 130
        finally:
            self.http.close()

    def _run(self) -> int:
        s = self.s
        s.say(
            "[bold]Runpod setup[/bold]  [dim](Ctrl+C stops; each step saves only when done)[/dim]"
        )
        for step in (
            self.step_api_key,
            self.step_account,
            self.step_volume,
            self.step_s3_keys,
            self.step_gpu_types,
            self.step_limits,
        ):
            if not step():
                break
        return self.finish()

    # -- 1. api key --

    def step_api_key(self) -> bool:
        s = self.s
        state, _ = self.ctx().balance()
        if state == "ok":
            s.say("[green]ok[/green]  Runpod API key works")
            return True
        if state == "unreachable":
            error("Could not reach Runpod to check the API key. Check your connection and retry.")
            return False
        s.say("\n[bold]Runpod API key[/bold]")
        if state == "rejected":
            s.say("[yellow]Runpod rejected the key that is set; you need a new one.[/yellow]")
        s.say(
            f"Create one in the console (Settings > API Keys; Restricted or Read/Write), then "
            f"paste it here. It is hidden as you type, checked with Runpod, and only saved to "
            f"{safe_text(str(s.env_path))} if you say so."
        )
        s.open_page(steps.CONSOLE_SETTINGS_URL)
        for attempt in range(KEY_TRIES):
            key = s.secret(f"{steps.ENV_API_KEY} (Enter to skip)")
            if not key:
                error("No key entered. Nothing can be set up without one.")
                return False
            probe = Context(env={steps.ENV_API_KEY: key}, http=self.http)
            result, _ = probe.balance()
            if result == "ok":
                s.say("[green]Runpod accepted the key.[/green]")
                s.save({steps.ENV_API_KEY: key})
                return True
            if result == "unreachable":
                error("Could not reach Runpod to check the key. Nothing was saved; retry later.")
                return False
            left = KEY_TRIES - attempt - 1
            error("Runpod rejected that key" + (f" ({left} more tries)." if left else "."))
        error("Giving up on the API key. Nothing was saved.")
        return False

    # -- 2. account credit --

    def step_account(self) -> bool:
        s = self.s
        first = True
        while True:
            ctx = self.ctx()
            status = steps.check_account(ctx)
            if status.state == "ok":
                s.say(f"[green]ok[/green]  account: {safe_text(status.detail)}")
                return True
            if ctx.balance()[0] != "ok":
                warn(f"Could not check the account credit: {status.detail}")
                return True  # not a reason to stop: the final check reports it
            if first:
                s.say("\n[bold]Credit[/bold]")
                s.say(
                    "Your account has no credit. Runpod is prepaid and bills by the second, so a "
                    "few dollars is enough for several test runs."
                )
                s.open_page(steps.CONSOLE_BILLING_URL)
                first = False
            answer = typer.prompt(
                "Press Enter to check again (or type s to skip)", default="", show_default=False
            )
            if answer.strip().lower().startswith("s"):
                s.say("[dim]Skipped. Jobs will fail until the account has credit.[/dim]")
                return True

    # -- 3. volume --

    def step_volume(self) -> bool:
        s = self.s
        ctx = self.ctx()
        volume_ok = steps.check_volume(ctx)
        if volume_ok.state == "ok" and steps.check_datacenter(ctx).state == "ok":
            s.say(f"[green]ok[/green]  volume: {safe_text(volume_ok.detail)}")
            return True
        volumes = ctx.volumes()
        if volumes is None:
            error("Could not list your network volumes. Check your connection and retry.")
            return False
        s.say("\n[bold]Network volume[/bold]  [dim](holds your data and the results)[/dim]")
        chosen: tuple[str, str] | None = None
        if volume_ok.state == "ok":  # only the datacenter setting is missing: it is the volume's
            datacenter = steps._volume_datacenter(ctx) or ""
            if datacenter.upper() in steps.s3_datacenters():
                chosen = (ctx.value(steps.ENV_VOLUME_ID), datacenter)
        if chosen is None:
            chosen = self._pick_volume(volumes)
        if chosen is None:
            return False
        volume_id, datacenter = chosen
        s.save({steps.ENV_VOLUME_ID: volume_id, steps.ENV_DATACENTER: datacenter.upper()})
        return True

    def _pick_volume(self, volumes: Sequence[Mapping[str, Any]]) -> tuple[str, str] | None:
        s = self.s
        usable = [
            v for v in volumes if str(v.get("dataCenter", "")).upper() in steps.s3_datacenters()
        ]
        if volumes:
            self._volume_table(volumes)
        if not usable:
            s.say(
                "None of your volumes can be used (chasm needs Runpod's S3 API)."
                if volumes
                else "You have no network volumes yet."
            )
            return self._create_volume()
        named = [v for v in usable if v.get("name") == steps.DEFAULT_VOLUME_NAME]
        if named:
            v = named[0]
            if s.ask(f"Use your volume '{steps.DEFAULT_VOLUME_NAME}' ({safe_text(str(v['id']))})?"):
                return str(v["id"]), str(v["dataCenter"])
        default = "c" if named or not usable else "1"
        while True:
            answer = s.text(
                f"Use which volume? Number 1-{len(usable)}, or c to create a new one", default
            ).lower()
            if answer == "c":
                return self._create_volume()
            picked = parse_selection(answer, len(usable))
            if picked and len(picked) == 1:
                v = usable[picked[0] - 1]
                return str(v["id"]), str(v["dataCenter"])
            error(f"Enter a number from 1 to {len(usable)}, or c.")

    def _volume_table(self, volumes: Sequence[Mapping[str, Any]]) -> None:
        table = Table(title="Your network volumes")
        for col in ("#", "id", "name", "size", "datacenter", "chasm can use it"):
            table.add_column(col)
        number = 0
        for v in volumes:
            ok = str(v.get("dataCenter", "")).upper() in steps.s3_datacenters()
            number += ok
            table.add_row(
                str(number) if ok else "-",
                safe_text(str(v.get("id", ""))),
                safe_text(str(v.get("name", ""))),
                f"{v.get('size', '?')} GB",
                safe_text(str(v.get("dataCenter", ""))),
                "[green]yes[/green]" if ok else "[red]no: no S3 API there[/red]",
            )
        self.s.con.print(table)

    def _create_volume(self) -> tuple[str, str] | None:
        s = self.s
        try:
            ensure_creation_allowed()
        except typer.Exit:
            return None  # the reason is already on stderr
        if not s.ask("Create a new network volume now?", True):
            return None
        name = s.text("Volume name", steps.DEFAULT_VOLUME_NAME) or steps.DEFAULT_VOLUME_NAME
        size = self._ask_size()
        datacenter = self._ask_datacenter()
        monthly = size * PRICE_PER_GB_MONTH
        s.say(
            f"\n{size} GB in {datacenter}: about [bold]${monthly:.2f} a month[/bold] "
            f"(estimate at ${PRICE_PER_GB_MONTH:.2f} per GB-month), billed until you delete the "
            "volume in the Runpod console."
        )
        if not s.ask(
            f"Create volume '{safe_text(name)}' ({size} GB, {datacenter})?", False, always=True
        ):
            s.say("[dim]Nothing was created.[/dim]")
            return None
        try:
            created = create_volume_audited(name, size, datacenter, monthly, self.api_factory)
        except typer.Exit:
            return None
        s.say(f"[green]Created volume {safe_text(created.id)} in {safe_text(datacenter)}.[/green]")
        return created.id, created.datacenter or datacenter

    def _ask_size(self) -> int:
        while True:
            if self.s.yes:
                return steps.VOLUME_GB
            raw = str(typer.prompt("Size in GB (10 is the minimum)", default=str(steps.VOLUME_GB)))
            if raw.strip().isdigit() and MIN_VOLUME_GB <= int(raw) <= MAX_VOLUME_GB:
                return int(raw)
            error(f"Enter a whole number from {MIN_VOLUME_GB} to {MAX_VOLUME_GB}.")

    def _ask_datacenter(self) -> str:
        s = self.s
        datacenters = sorted(steps.s3_datacenters())
        stock: dict[str, GpuOffer | None] = {}
        try:
            api = self.api_factory()
            try:
                stock = datacenter_stock(api.gpu_offers(cloud="SECURE"), datacenters)
            finally:
                api.close()
        except ComputeError as exc:
            warn(f"Could not read live GPU availability ({exc}); choosing without it.")
        table = Table(title="Datacenters with an S3 API (chasm needs it)")
        for col in ("#", "datacenter", "cheapest GPU in stock now"):
            table.add_column(col)
        for number, dc in enumerate(datacenters, 1):
            offer = stock.get(dc)
            if offer:
                note = f"{safe_text(offer.id)}  ${offer.price:.2f}/h  ({offer.memory_gb} GB)"
            else:
                note = "[dim]none right now[/dim]" if stock else "[dim]unknown[/dim]"
            table.add_row(str(number), dc, note)
        s.con.print(table)
        stocked = [i for i, dc in enumerate(datacenters, 1) if stock.get(dc)]
        preferred = datacenters.index(steps.DEFAULT_DATACENTER) + 1
        default = preferred if preferred in stocked or not stocked else stocked[0]
        while True:
            answer = s.text(
                "Datacenter number (GPUs can only run next to the volume)", str(default)
            )
            picked = parse_selection(answer, len(datacenters))
            if picked and len(picked) == 1:
                return datacenters[picked[0] - 1]
            error(f"Enter a number from 1 to {len(datacenters)}.")

    # -- 4. S3 keys --

    def step_s3_keys(self) -> bool:
        s = self.s
        ctx = self.ctx()
        if steps.check_s3_keys(ctx).state == "ok" and steps.check_s3_access(ctx).state == "ok":
            s.say("[green]ok[/green]  S3 keys work on the volume")
            return True
        if steps.check_volume(ctx).state != "ok" or steps.check_datacenter(ctx).state != "ok":
            warn("Skipping the S3 keys: the volume is not set up yet.")
            return False
        s.say("\n[bold]S3 keys for the volume[/bold]")
        s.say(
            "Runpod only lets you create these in the console (Credentials > S3 API keys > "
            f"Create). The access key starts with user_ and is {steps.ENV_S3_ACCESS_KEY}; the "
            f"secret starts with rps_ and is {steps.ENV_S3_SECRET_KEY} (shown once). They are "
            f"not the API key. Both are hidden here and tested on your volume before saving."
        )
        s.open_page(steps.CONSOLE_CREDENTIALS_URL)
        volume = {steps.ENV_VOLUME_ID: ctx.value(steps.ENV_VOLUME_ID)}
        volume[steps.ENV_DATACENTER] = ctx.value(steps.ENV_DATACENTER)
        for attempt in range(KEY_TRIES):
            access = s.secret(f"{steps.ENV_S3_ACCESS_KEY} (user_..., Enter to skip)")
            if not access:
                break
            secret = s.secret(f"{steps.ENV_S3_SECRET_KEY} (rps_...)")
            if not access.startswith("user_") or not secret.startswith("rps_"):
                error(
                    "The access key must start with user_ and the secret with rps_ "
                    "(the API key is a different thing)."
                )
                continue
            keys = {steps.ENV_S3_ACCESS_KEY: access, steps.ENV_S3_SECRET_KEY: secret}
            register_secret(access)
            register_secret(secret)
            result = steps.check_s3_access(
                Context(env={**volume, **keys}, s3_factory=self.s3_factory)
            )
            if result.state == "ok":
                s.say("[green]The volume accepted the keys.[/green]")
                s.save(keys)
                return True
            error(f"The volume check failed: {result.detail}.")
            if attempt < KEY_TRIES - 1:
                s.say("Check you copied the whole key, and that it belongs to this account.")
        error("No working S3 keys. Nothing was saved; run `chasm runpod setup` to try again.")
        return False

    # -- 5. GPU types --

    def step_gpu_types(self) -> bool:
        s = self.s
        ctx = self.ctx()
        if steps.check_gpu_types(ctx).state == "ok":
            s.say("[green]ok[/green]  default GPU types are set")
            return True
        datacenter = ctx.value(steps.ENV_DATACENTER)
        try:
            api = self.api_factory()
            try:
                offers = api.gpu_offers(cloud="SECURE")
            finally:
                api.close()
        except ComputeError as exc:
            warn(f"Could not read the GPU list ({exc}); skipping (pass --gpu per job instead).")
            return True
        rows = [o for o in offers if o.memory_gb >= MIN_GPU_GB and in_stock(o, datacenter)]
        if not rows:
            warn(f"No GPU with {MIN_GPU_GB} GB or more is in stock in {datacenter} right now.")
            return True
        s.say("\n[bold]Default GPUs[/bold]  [dim](tried in the order you choose)[/dim]")
        table = Table(title=f"GPUs in stock in {datacenter}, cheapest first")
        for col in ("#", "id", "VRAM", "$/hr", "availability"):
            table.add_column(col)
        for number, o in enumerate(rows, 1):
            table.add_row(
                str(number),
                safe_text(o.id),
                f"{o.memory_gb} GB",
                f"{o.price:.2f}",
                safe_text(o.datacenters.get(datacenter, "")),
            )
        s.con.print(table)
        default = ",".join(str(n) for n in default_gpu_picks(rows))
        while True:
            answer = s.text("Pick GPUs by number, e.g. 1,3 (best choice first)", default)
            picked = parse_selection(answer, len(rows))
            if picked:
                break
            error(f"Enter numbers from 1 to {len(rows)} separated by commas.")
        s.save({steps.ENV_GPU_TYPES: ",".join(rows[n - 1].id for n in picked)})
        return True

    # -- 6. limits --

    def step_limits(self) -> bool:
        s = self.s
        if steps.check_limits(self.ctx()).state == "ok":
            s.say("[green]ok[/green]  spending limit per job is set")
            return True
        s.say("\n[bold]Spending limit[/bold]")
        s.say("Every job is stopped after this many hours even if something hangs.")
        while True:
            raw = s.text("Default maximum hours per job", f"{DEFAULT_HOURS:g}")
            try:
                hours = float(raw)
            except ValueError:
                hours = 0.0
            if 0 < hours <= 24 * 30:
                break
            error("Enter a number of hours above 0 (for example 4).")
        s.save({steps.ENV_MAX_HOURS: f"{hours:g}"})
        return True

    # -- 7. finish --

    def finish(self) -> int:
        s = self.s
        results = steps.run_checks(self.ctx())
        ready = steps.is_ready(results)
        s.say("\n[bold]Summary[/bold]")
        if s.saved:
            s.say(f"Wrote to {safe_text(str(s.env_path))}: {', '.join(dict.fromkeys(s.saved))}")
        else:
            s.say("Nothing new was written to a file.")
        if s.unsaved:
            s.say(f"[yellow]Used for this run only:[/yellow] {', '.join(dict.fromkeys(s.unsaved))}")
        for r in results:
            if r.status.state != "ok" and r.step.required:
                s.say(f"[red]still to do:[/red] {safe_text(r.step.title)}")
        if not ready:
            s.say("Run `chasm runpod setup` again to continue.")
            return 1
        s.say("[green]Ready.[/green]")
        command = first_test_command(self.drawings)
        if command and s.ask("Show the safe first test command (it only prints a plan)?", True):
            s.say(f"\n  {safe_text(command)}\n", soft_wrap=True)
            s.say(
                "[dim]This shows the plan and starts nothing. chasm does not run it for you.[/dim]"
            )
        return 0
