"""SWPC (Boulder) full-sun drawings from NOAA NGDC: directory listing, download, PDF -> JPG.

Domain layer: no typer, no rich, never prints. Raises `SwpcError`.
"""

from chasm.swpc.download import (
    DrawingResult,
    convert_pdf,
    download_drawings,
    is_present,
    require_pdf_support,
    target_path,
)
from chasm.swpc.listing import (
    BASE_URL,
    DEFAULT_DELAY,
    USER_AGENT,
    Drawing,
    SwpcError,
    Throttle,
    fetch_month,
    fetch_year,
    make_client,
    month_url,
    parse_listing,
)

__all__ = [
    "BASE_URL",
    "DEFAULT_DELAY",
    "USER_AGENT",
    "Drawing",
    "DrawingResult",
    "SwpcError",
    "Throttle",
    "convert_pdf",
    "download_drawings",
    "fetch_month",
    "fetch_year",
    "is_present",
    "make_client",
    "month_url",
    "parse_listing",
    "require_pdf_support",
    "target_path",
]
