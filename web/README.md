# CHASM annotation web app (frontend)

Next.js (App Router, TypeScript strict) compiled to a **static export**. The Python package serves
the result, so end users never need Node: `chasm gui` serves `src/chasm/gui/static/`.

The API it talks to is specified in `../docs/gui-api-contract.md`; every behaviour has an ID
(SCR-, KEY-, SEL-, MRG-, ...) in `../docs/gui-parity-matrix.md`, and test names carry those IDs.

## Layout

- `src/lib/` pure logic, unit tested: `hit-test`, `state` (reducer), `keys`, `validation`,
  `thumbnail`, `colors`, `api` (typed client, base-URL override).
- `src/components/` React components (`App` composes them; the API is passed in so tests can mock it).
- `src/app/` the single page and global CSS (system fonts only, no network assets).
- `e2e/` Playwright specs; `e2e/support.ts` starts a real `chasm gui` per test.

## Classic UI

A second look that mirrors the original Tkinter tool (Fig. 3 of the CHASM paper): flat grey window, raised
buttons, no header/status bar/legend. Same state and shortcuts, different layout (`ClassicControls.tsx`,
`classic.css`, all scoped to `html[data-ui="classic"]`). **Classic is the default**; the modern UI is one click away.

- Switch live with the raised "Switch to Modern UI" button (top right of classic) / "Switch to Classic UI"
  button (modern header); the choice is kept in `localStorage` (`chasm-ui`). Precedence: `?ui=` > stored > classic.
- `?ui=classic` or `?ui=modern` forces a mode for that page load without changing the stored choice.
- Progress and the unsaved mark move into the tab title: `CHASM - 3 of 1448 <file>.jpg *`.
- `npx playwright test` runs the `selection`, `merge`, `annotate` and `keys` specs in both modes, plus
  `e2e/classic.spec.ts`, `pointer.spec.ts` and `perf.spec.ts` (classic only; they build a real-size 3010x2296 /
  3300x2550 fixture with `e2e/fixtures/large_dataset.py`, set `PERF_THROTTLE=6` to emulate a slow CPU), which also writes `e2e/screenshots/classic.png` (gitignored) at 1440x900.

## Develop against a running server

```
uv run chasm gui --no-browser --port 8765          # in the repo root (needs `uv sync --extra gui`)
cd web && NEXT_PUBLIC_CHASM_API=http://127.0.0.1:8765 npm run dev
```

(`next dev` serves the UI on :3000 and calls the API on :8765. The server's loopback-host check is
satisfied because the request still goes to 127.0.0.1.)

## Rebuild the bundle served by `chasm gui`

```
cd web && npm install && npm run build      # writes src/chasm/gui/static/
```

`npm run build` = `next build` + `scripts/export-static.mjs`, which replaces only
`src/chasm/gui/static/`. Commit the result (git installs of the package do not run npm).

## Tests

```
npm test             # Vitest: lib + component tests (jsdom, mocked API), ~10 s
npx tsc --noEmit     # type check (npm run lint)
npm run test:e2e     # Playwright + real `chasm gui`, needs the bundle built and `npx playwright install chromium`
```

Each Playwright test builds a fresh synthetic dataset (`tests/gui_dataset.py`, published layout,
200x150 drawings) in a temp folder and starts its own server on a free port, so tests may write to
disk. To run one file: `npx playwright test e2e/merge.spec.ts`.
