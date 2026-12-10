"""The CHASM annotation web app: a FastAPI backend serving a prebuilt static frontend.

Needs the `gui` extra (`uv sync --extra gui`). Layout: `config` (options, `GuiError`),
`imaging` (display JPEG), `masks` (packing, polygons, merge/subtract), `store` (annotation and
mask-file lookup, saving), `session` (cursor, cache, payloads), `api` (routes), `app` (factory).
"""
