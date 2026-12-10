"""`chasm gui` — the annotation web app (needs the `gui` extra: `uv sync --extra gui`)."""

import contextlib
import dataclasses
import threading
import webbrowser
from pathlib import Path
from typing import Annotated

import typer

from chasm.ui import JsonOpt, console_for, emit_json, fail, guard_output, out, safe_text, warn

DEFAULT_DATA = Path("data")
DEFAULT_SAVE = Path("processed_data/tool_selections")


def gui(
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Folder holding the extracted Zenodo data (drawings/ and sam_masks/ inside it). "
            "Default: ./data.",
            envvar="CHASM_GUI_DATA_DIR",
        ),
    ] = None,
    drawings: Annotated[
        Path | None,
        typer.Option(
            "--drawings",
            help="Folder of SWPC drawings (JPEGs). Default: <data-dir>/drawings.",
            envvar="CHASM_GUI_DRAWINGS",
        ),
    ] = None,
    sam_masks: Annotated[
        Path | None,
        typer.Option(
            "--sam-masks",
            help="Folder of SAM mask files (.npz). Default: <data-dir>/sam_masks.",
            envvar="CHASM_GUI_SAM_MASKS",
        ),
    ] = None,
    save_dir: Annotated[
        Path,
        typer.Option(
            "--save-dir",
            help="Where annotations are written (<save-dir>/<year>/DATA-<drawing>.npz + .json). "
            "Never inside the data folder, which the GUI only reads.",
            envvar="CHASM_GUI_SAVE_DIR",
        ),
    ] = DEFAULT_SAVE,
    port: Annotated[
        int,
        typer.Option(
            "--port", help="Port to listen on (0 picks a free one).", envvar="CHASM_GUI_PORT"
        ),
    ] = 8765,
    host: Annotated[str, typer.Option("--host", help="Address to listen on.")] = "127.0.0.1",
    no_browser: Annotated[
        bool, typer.Option("--no-browser", help="Don't open the page in a browser.")
    ] = False,
    min_area: Annotated[
        int, typer.Option("--min-area", help="Hide masks smaller than this many pixels.")
    ] = 5000,
    max_area: Annotated[
        int, typer.Option("--max-area", help="Hide masks larger than this many pixels.")
    ] = 1_000_000,
    allow_remote: Annotated[
        bool,
        typer.Option(
            "--allow-remote", help="Listen on a non-local address (the app has no login)."
        ),
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """Annotate coronal holes in a browser.

    Pick SAM masks on each SWPC drawing and label them. Runs on this machine
    only and keeps going until you press Ctrl+C.

    Annotations are saved in the published CHASM-SWPC format (an .npz per
    drawing, plus a .json copy). Drawings that already have one are skipped.

    Example: chasm gui --data-dir ~/chasm/data --save-dir ~/chasm/processed_data/tool_selections
    """
    from chasm.gui.config import AreaFilter, GuiConfig

    root = data_dir if data_dir is not None else DEFAULT_DATA
    guard_output("--save-dir", save_dir, root)
    config = GuiConfig(
        drawings=drawings if drawings is not None else root / "drawings",
        sam_masks=sam_masks if sam_masks is not None else root / "sam_masks",
        save_dir=save_dir,
        host=host,
        port=port,
        area=AreaFilter(min_area, max_area),
        allow_remote=allow_remote,
    )
    problems = config.problems()
    if problems:
        for p in problems:
            warn(p)
        raise fail(
            "Cannot start the annotation app. "
            "Download the data with `chasm zenodo download` or point at it with the flags above.",
            2,
        )
    try:
        from chasm.gui import app as gui_app
    except ImportError as exc:
        raise fail(
            f"The web app needs the `gui` extra ({exc.name} is missing): `uv sync --extra gui`."
        ) from exc

    if config.port == 0:
        config = dataclasses.replace(config, port=gui_app.free_port(config.host))
    elif gui_app.port_in_use(config.host, config.port):
        raise fail(f"Port {config.port} is already in use. Pick another with --port (0 = any).", 2)
    if not config.static_ready:
        warn(
            "The web app bundle is missing (src/chasm/gui/static/), so only a placeholder page "
            "is served. Build it with `npm run build` in web/."
        )

    counts = gui_app.describe(config)
    shown = "localhost" if config.host == "127.0.0.1" else config.host
    url = f"http://{shown}:{config.port}/"
    con = console_for(json_out, out)
    con.print(
        f"Annotating {counts['drawings']} drawing(s), {counts['annotated']} already done. "
        f"Open [bold]{url}[/bold]  (Ctrl+C to stop)"
    )
    if json_out:
        emit_json(
            "gui",
            {
                "url": url,
                "host": config.host,
                "port": config.port,
                "drawingsDir": safe_text(str(config.drawings)),
                "samMasksDir": safe_text(str(config.sam_masks)),
                "saveDir": safe_text(str(config.save_dir)),
                "drawings": counts["drawings"],
                "annotated": counts["annotated"],
                "staticBuilt": config.static_ready,
            },
            [],
        )
    if not no_browser and not json_out:
        threading.Timer(0.8, webbrowser.open, [url]).start()
    with contextlib.suppress(KeyboardInterrupt):
        gui_app.serve(config)
