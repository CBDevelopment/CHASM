"""SDO maps from JSOC (Stanford): queries, tolerance rule, export, 512 px conversion.

Domain layer: no typer, no rich, never prints. Raises `JsocError`. `drms`, astropy and sunpy (the
`jsoc` extra) are imported only when a download actually runs.
"""

from chasm.jsoc.client import EMAIL_ENV, JsocClient, check_email, make_client
from chasm.jsoc.fetch import (
    ItemResult,
    full_path,
    process_item,
    require_conversion_stack,
    run_items,
)
from chasm.jsoc.plan import (
    DEFAULT_TIME,
    DEFAULT_TOLERANCE_MINUTES,
    REQUESTS_PER_ITEM,
    Item,
    JsocError,
    build_items,
    dataset,
    pick_record,
    resolve_times,
    tolerance_rule,
)

__all__ = [
    "DEFAULT_TIME",
    "DEFAULT_TOLERANCE_MINUTES",
    "EMAIL_ENV",
    "REQUESTS_PER_ITEM",
    "Item",
    "ItemResult",
    "JsocClient",
    "JsocError",
    "build_items",
    "check_email",
    "dataset",
    "full_path",
    "make_client",
    "pick_record",
    "process_item",
    "require_conversion_stack",
    "resolve_times",
    "run_items",
    "tolerance_rule",
]
