"""The NGDC directory listing of the Boulder full-sun drawings (`<base>/<year>/<month>/`).

Each month is an Apache-style index page whose links name the files. The catalog is read at run
time (never hard-coded): a link counts only when its file name is exactly a drawing name (see
`chasm.data.names.drawing_source_time`), so foreign links and path tricks are ignored.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from urllib.parse import unquote, urljoin, urlsplit

import httpx

from chasm import __version__
from chasm.data.names import drawing_source_time

log = logging.getLogger(__name__)

BASE_URL = (
    "https://www.ngdc.noaa.gov/stp/space-weather/solar-data/solar-imagery/composites/"
    "full-sun-drawings/boulder/"
)
# Identifies the tool, nothing about the person running it.
USER_AGENT = f"chasm-cli/{__version__} (research data downloader)"
DEFAULT_DELAY = 0.5  # seconds between requests: be polite to a public archive


class SwpcError(Exception):
    """A drawing listing or download failed."""


@dataclass(frozen=True)
class Drawing:
    """One drawing file on the server."""

    when: datetime  # UTC time in the name
    ext: str  # "jpg" or "pdf" (what the server has)
    url: str

    @property
    def stem(self) -> str:
        return self.name.rsplit(".", 1)[0]

    @property
    def name(self) -> str:
        return unquote(urlsplit(self.url).path.rsplit("/", 1)[-1])

    @property
    def year(self) -> int:
        return self.when.year

    @property
    def day(self) -> str:
        return f"{self.when:%Y-%m-%d}"


class Throttle:
    """Waits `delay` seconds between consecutive requests (the first one is not delayed)."""

    def __init__(
        self,
        delay: float = DEFAULT_DELAY,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.delay = delay
        self._sleep = sleep
        self._clock = clock
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None and self.delay > 0:
            remaining = self.delay - (self._clock() - self._last)
            if remaining > 0:
                self._sleep(remaining)
        self._last = self._clock()


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.hrefs.extend(v for k, v in attrs if k == "href" and v)


def parse_listing(html: str, page_url: str) -> list[Drawing]:
    """Drawings linked from an index page, sorted by time.

    Only links on the same host with an exact drawing file name are kept. When a time is offered
    as both JPG and PDF the JPG wins (no conversion needed).
    """
    parser = _Links()
    parser.feed(html)
    host = urlsplit(page_url).netloc
    found: dict[datetime, Drawing] = {}
    for href in parser.hrefs:
        url = urljoin(page_url, href)
        parts = urlsplit(url)
        if parts.netloc != host:
            continue
        name = unquote(parts.path.rsplit("/", 1)[-1])
        when = drawing_source_time(name)
        if when is None:
            continue
        drawing = Drawing(when, name.rsplit(".", 1)[1], url.split("?")[0].split("#")[0])
        known = found.get(when)
        if known is None or (known.ext == "pdf" and drawing.ext == "jpg"):
            found[when] = drawing
    return [found[when] for when in sorted(found)]


def month_url(year: int, month: int, base: str = BASE_URL) -> str:
    return f"{base.rstrip('/')}/{year:04d}/{month:02d}/"


def make_client() -> httpx.Client:
    return httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(30.0, read=120.0),
        headers={"User-Agent": USER_AGENT},
    )


def fetch_month(
    client: httpx.Client, year: int, month: int, throttle: Throttle | None = None
) -> list[Drawing]:
    """The drawings of one month. A missing month page (404) is an empty month."""
    if throttle is not None:
        throttle.wait()
    url = month_url(year, month)
    try:
        resp = client.get(url)
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise SwpcError(f"Could not read {url}: {type(exc).__name__}") from exc
    return [d for d in parse_listing(resp.text, str(resp.url)) if d.when.month == month]


def fetch_year(client: httpx.Client, year: int, throttle: Throttle | None = None) -> list[Drawing]:
    """Every drawing of `year` (twelve month pages), sorted by time."""
    drawings: list[Drawing] = []
    for month in range(1, 13):
        drawings.extend(d for d in fetch_month(client, year, month, throttle) if d.year == year)
    return drawings
