"""Options for `chasm gui` and the error type shared by the backend modules."""

import ipaddress
from dataclasses import dataclass, field
from pathlib import Path

from chasm.data.swpc import MAX_AREA, MIN_AREA

DEFAULT_PORT = 8765
DISPLAY_EDGE = 1600  # long edge of the image sent to the browser, in pixels
STATIC_DIR = Path(__file__).parent / "static"


class GuiError(Exception):
    """An error with an HTTP status and a stable `code`, sent as `{"error": {...}}`.

    `index` is set when the error belongs to one drawing, so the browser can continue with
    `next` from that index.
    """

    def __init__(self, status: int, code: str, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.index = index


@dataclass(frozen=True)
class AreaFilter:
    """Masks are shown only if `min_area <= area <= max_area` (full-resolution pixels)."""

    min_area: int = MIN_AREA
    max_area: int = MAX_AREA

    def accepts(self, area: int) -> bool:
        return self.min_area <= area <= self.max_area


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class GuiConfig:
    drawings: Path = Path("data/drawings")
    sam_masks: Path = Path("data/sam_masks")
    save_dir: Path = Path("processed_data/tool_selections")
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    area: AreaFilter = field(default_factory=AreaFilter)
    display_edge: int = DISPLAY_EDGE
    allow_remote: bool = False
    static_dir: Path | None = STATIC_DIR  # None or a missing folder serves a placeholder page

    def problems(self) -> list[str]:
        """Everything wrong with these options (empty when they are usable)."""
        out: list[str] = []
        if not self.allow_remote and not is_loopback(self.host):
            out.append(
                f"Refusing to listen on {self.host!r}: the app has no login, so it only binds "
                "to this machine. Use --host 127.0.0.1, or --allow-remote if you know the "
                "network is trusted."
            )
        if self.area.min_area < 0 or self.area.min_area > self.area.max_area:
            out.append(
                f"--min-area ({self.area.min_area}) must be >= 0 and <= --max-area "
                f"({self.area.max_area})."
            )
        if not self.drawings.is_dir():
            out.append(f"Drawings folder not found: {self.drawings}")
        if not self.sam_masks.is_dir():
            out.append(f"SAM masks folder not found: {self.sam_masks}")
        if not 0 <= self.port <= 65535:
            out.append(f"Port must be 0-65535, got {self.port}.")
        return out

    @property
    def static_ready(self) -> bool:
        return self.static_dir is not None and (self.static_dir / "index.html").is_file()
