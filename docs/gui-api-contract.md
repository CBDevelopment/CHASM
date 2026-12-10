# GUI API contract (source of truth for backend and frontend)

Decisions: all 15 items in `docs/gui-parity-matrix.md` section 1 are approved as recommended. IDs of
behaviours (KEY-xx, SEL-xx, ...) refer to that matrix. Published data formats: `docs/gui-data-formats.md`.

## Launch

`chasm gui [--drawings data/drawings] [--sam-masks data/sam_masks] [--save-dir processed_data/tool_selections]
[--host 127.0.0.1] [--port 8765 (0 = free port)] [--no-browser] [--min-area 5000] [--max-area 1000000]`
Env: `CHASM_GUI_DRAWINGS`, `CHASM_GUI_SAM_MASKS`, `CHASM_GUI_SAVE_DIR`, `CHASM_GUI_PORT`. Binds to
127.0.0.1 only (refuse other hosts without `--allow-remote`). Prints the URL on stdout. Serves the
prebuilt static export from `chasm/gui/static/` at `/` and the API under `/api`. Needs extra `gui`
(`fastapi`, `uvicorn`); a clear error with `uv sync --extra gui` when missing. `--json` emits
`{url, port, drawings, annotated}` once at startup (then keeps running).

## Model

- Server state: ordered drawing list (`Study`), cursor, per-drawing mask cache (full-res masks, kept
  server side, LRU of ~3 drawings), derived masks from merge/subtract.
- Mask ids: `"m<index>"` for SAM masks (the original `arr_<index>`), `"d<n>"` for derived
  (merge/subtract) masks, unique within a drawing.
- Display scale: drawings are shown with long edge <= 1600 px; `scale = full_width / display_width`.
  All coordinates sent to the browser are in display pixels.

## Endpoints (JSON; errors are `{"error": {"code": str, "message": str}}` with 4xx/5xx)

| Method, path | Body | Response |
|---|---|---|
| GET `/api/session` | | `{total, done, config: {min_area, max_area}, current: int \| null}` |
| POST `/api/session/next` | `{from: int \| null}` | `{drawing: DrawingPayload}` or `{finished: true}`; moves to the next drawing after `from` (or the first) that has no annotation file; clamps nothing, signals end with `finished` |
| POST `/api/session/previous` | `{from: int}` | `{drawing: DrawingPayload}`; clamped at index 0 (returns drawing 0) |
| GET `/api/drawings/{i}` | | `{drawing: DrawingPayload}` (also used for reload) |
| GET `/api/drawings/{i}/image` | | `image/jpeg`, display-size |
| POST `/api/drawings/{i}/merge` | `{ids: [str, ...>=2]}` | `{mask: MaskPayload}`: logical OR; 422 if result empty |
| POST `/api/drawings/{i}/subtract` | `{ids: [a, b]}` | `{mask: MaskPayload}`: `a & ~b`; exactly two ids; 422 if result empty |
| POST `/api/drawings/{i}/save` | `SaveRequest` | `{saved: true, npz: path, json: path, warnings: [str]}` |

```
DrawingPayload = {
  index: int, name: str, year: str, date: "YYYY-MM-DD", time: "HH:MM" | null,
  width: int, height: int,                    # full resolution
  display_width: int, display_height: int, scale: float,
  image_url: str,                             # /api/drawings/{i}/image
  masks: MaskPayload[],                       # area-filtered, in original index order
  existing: SavedSelection | null,            # previously saved annotation for this drawing
  warnings: str[]                             # e.g. several mask files share a date
}
MaskPayload = {
  id: str, area: int, predicted_iou: float | null, derived: bool,
  bbox: [x, y, w, h],                         # display pixels
  polygons: [[ [x, y], ... ], ...]            # external contours, display pixels, holes filled
}
SavedSelection = {
  annotations: [{mask: MaskPayload, confidence: "1".."4", id: str, polarity: "+" | "-", flagged: bool}],
  true_chs: int, quality: "Good" | "Bad", elapsed_seconds: float
}
SaveRequest = {
  annotations: [{mask_id: str, confidence: "1".."4", id: str, polarity: "+" | "-", flagged: bool}],
  true_chs: int,            # required, >= 0
  no_ch: bool,              # true only allowed with zero annotations (else 422)
  quality: "Good" | "Bad",
  elapsed_seconds: float    # active seconds spent on this drawing in this session (added to stored)
}
```

Save rules: `Annotation.validate()` from `chasm.data.swpc` (422 listing problems); `All Detected` =
`sam_detected == true_chs` where `sam_detected` = number of annotations; duplicate mask/empty or repeated
id are warnings in the response, not errors; writes `DATA-<stem>.npz` (published schema) and
`DATA-<stem>.json` (RLE masks, plus `elapsed_seconds`, `selected_at`) under `<save-dir>/<year>/`; atomic.
A drawing with an existing legacy-named file counts as done.

## Frontend behaviour owned by the browser

Hit-testing (bottom-most first, `D` cycles upward), colours seeded per mask index, hide-all on click,
red outline for the selected mask, `Space` redraw, merge/subtract queue (UI state), form state and reset
rules, validation messages before calling save, "leave page?" prompt when unsaved, shortcut handling.
Matrix IDs decide exact behaviour; new improvements IMP-01..11 are in the matrix section 3.

## Backend notes (where the contract was silent; implemented in `src/chasm/gui/`)

- **Errors carry `index`.** When a drawing cannot be opened (`bad_image`, `no_mask_file`,
  `shape_mismatch`, `bad_mask_file`; all 422), the error object also has `index`:
  `{"error": {"code", "message", "index"}}`. The browser shows the message and continues with
  `POST /api/session/next {"from": index}`. Other codes: `unknown_drawing` (404), `unknown_mask`
  (404), `need_two_masks`, `duplicate_ids`, `empty_result`, `no_ch_with_annotations`,
  `nothing_to_save`, `invalid_annotation`, `invalid_request` (all 422), `save_failed` (500),
  `bad_host` (403), `not_found` (404 for an unknown route).
- **Save with nothing to save is refused.** Zero annotations and `no_ch: false` returns 422
  `nothing_to_save` (the browser should show its "Skip without saving / Mark no CH" prompt first).
  `no_ch: true` with annotations is 422 `no_ch_with_annotations`.
- **Merge/subtract hide their operands server-side too.** The operands (and not the result) disappear
  from `masks` when the drawing is reloaded, and cannot be merged again (404 `unknown_mask`); they can
  still be named in `save` (`mask_id`), so a stale browser cannot lose work. The result is `d<n>`.
  Derived masks live only as long as the drawing stays in the server cache (last 3 drawings).
- **Saved annotation masks in `existing`.** Each is matched pixel-for-pixel to a SAM mask and reuses
  its `m<i>` id; one that matches none (a merged mask from an earlier session) is registered as a
  hidden `d<n>` so it can be re-saved. Masks of another size than the drawing are skipped, with a
  warning on the drawing.
- **Legacy files.** A file named `<basename.split('.')[0][:-4]>.npz` anywhere under `--save-dir`
  counts as done and is loaded as `existing`; new files always use the published name.
- **Selection time** accumulates in `DATA-<stem>.json` (`elapsed_seconds`, `selected_at`); the `.npz`
  keys stay exactly the published five. `existing.elapsed_seconds` is the stored total.
- **Empty ids.** `chasm.data.swpc.Annotation.validate()` treats an empty id as invalid, but decision 6
  says warn only, so the backend saves through `GuiAnnotation` (`gui/store.py`), which drops that one
  check. Confidence/polarity/quality domains are enforced by request validation (422).
- **Mask file styles.** Only the two in `chasm.data.names.SAM_MASK_SUFFIXES` are matched (`_SAMMask.npz`
  published, `-SAM_masks.npz` from `chasm sam process-swpc`); the matrix's third style
  (`-masks.npz`) is not in the shared rules and was dropped. Several files for one date: same HH-MM
  wins, else first by name plus a warning in `warnings`.
- **Performance design.** Full-resolution masks are not held in memory: a SAM mask keeps its outline
  and is re-read from its `.npz` member when a merge/save needs it. Loading decodes members in 4
  threads (zlib and OpenCV release the GIL). Real data (`data/`, drawing 0, 3010x2296, 147 masks in
  the file, 60 after the filter): cold `GET /api/drawings/0` 1.8 s (was 9.5 s), warm 6 ms, payload
  48 KB, image 0.12 s, merge 0.16 s.
- **Security.** Requests whose `Host` is not loopback (or the configured host) get 403 `bad_host` (DNS
  rebinding guard); `chasm gui` refuses non-loopback `--host` without `--allow-remote`. Routes take
  integer indices only, so no file name ever comes from the client.
- **Not built.** Background prefetch of the next drawing (NAV-11, the cold load is fast enough for
  now), the single-session lock (ERR-08), per-row add/delete endpoints (the browser sends the whole
  list in `save`), and undo of merges (IMP-11).
- **Dependencies.** The `gui` extra is `fastapi`, `uvicorn[standard]` and `opencv-python-headless`
  (outline extraction). `src/chasm/gui/static/` is shipped in the wheel via hatch `artifacts`.
- **Tests.** `tests/gui_dataset.py` builds the synthetic dataset (run `uv run python
  tests/gui_dataset.py <dir>`; it prints a JSON line with the paths and `min_area`/`max_area` to pass
  to `chasm gui`: 100 and 10000, because the default 5000 would hide the 200x150 fixture masks).
