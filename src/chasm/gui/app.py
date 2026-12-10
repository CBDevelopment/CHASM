"""The FastAPI application: API under `/api`, the prebuilt frontend at `/`."""

import logging
import socket
from collections.abc import Awaitable, Callable
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from chasm.gui.api import build_router
from chasm.gui.config import GuiConfig, GuiError, is_loopback
from chasm.gui.session import Session

log = logging.getLogger(__name__)

PLACEHOLDER = """<!doctype html><meta charset="utf-8"><title>CHASM annotation tool</title>
<body style="font:16px system-ui;max-width:42rem;margin:4rem auto;padding:0 1rem">
<h1>The web app is not built yet</h1>
<p>The API is running (<a href="/api/session">/api/session</a>), but this install has no
prebuilt frontend. Build it once with <code>npm install &amp;&amp; npm run build</code> in
<code>web/</code> (it writes <code>src/chasm/gui/static/</code>), then restart
<code>chasm gui</code>.</p></body>"""


def _error(status: int, code: str, message: str, index: int | None = None) -> JSONResponse:
    body: dict[str, object] = {"code": code, "message": message}
    if index is not None:
        body["index"] = index
    return JSONResponse({"error": body}, status_code=status)


def create_app(config: GuiConfig) -> FastAPI:
    """Build the app for `config`. Does not bind a port (see `commands.gui` for `serve`)."""
    app = FastAPI(title="CHASM annotation tool", docs_url=None, redoc_url=None, openapi_url=None)
    session = Session(config)
    app.state.session = session
    app.state.config = config

    @app.middleware("http")
    async def only_this_machine(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # A web page on another site must not be able to reach a local, login-free app by
        # pointing its own hostname at 127.0.0.1 (DNS rebinding).
        host = urlsplit("//" + request.headers.get("host", "")).hostname or ""
        if not config.allow_remote and not (is_loopback(host) or host == config.host):
            return _error(403, "bad_host", f"Requests for host {host!r} are refused.")
        return await call_next(request)

    @app.exception_handler(GuiError)
    async def gui_error(_: Request, exc: GuiError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message, exc.index)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", ())[1:])
        return _error(422, "invalid_request", f"{where}: {first.get('msg', 'invalid request')}")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(
            exc.status_code, "not_found" if exc.status_code == 404 else "error", str(exc.detail)
        )

    app.include_router(build_router(session))
    if config.static_ready and config.static_dir is not None:
        app.mount("/", StaticFiles(directory=config.static_dir, html=True), name="static")
    else:

        @app.get("/", response_class=HTMLResponse)
        def placeholder() -> str:
            return PLACEHOLDER

    return app


def free_port(host: str) -> int:
    """A port the OS says is free right now (for `--port 0`)."""
    with socket.socket() as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def port_in_use(host: str, port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex((host, port)) == 0


def describe(config: GuiConfig) -> dict[str, int]:
    """Counts for the startup record: drawings found and how many already have annotations."""
    info = Session(config).info()
    return {"drawings": info["total"], "annotated": info["done"]}


def serve(config: GuiConfig) -> None:
    """Run the app until interrupted. Imports uvicorn lazily (it is in the `gui` extra)."""
    import uvicorn

    uvicorn.run(create_app(config), host=config.host, port=config.port, log_level="warning")
