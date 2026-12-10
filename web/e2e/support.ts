import { test as base, expect, type Locator, type Page } from "@playwright/test";
import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const REPO = resolve(import.meta.dirname, "..", "..");

// Fixture geometry (tests/gui_dataset.py): drawings are 200x150, display scale 1.
export const W = 200;
export const H = 150;
export const POINTS = {
  m0Only: [20, 20] as const, // rows 10:50, cols 10:60 minus the overlap
  m1Only: [80, 60] as const, // rows 30:70, cols 40:90 minus the overlap
  overlap: [50, 40] as const, // m0 and m1
  m2: [125, 100] as const,
  m3: [30, 130] as const,
  m3Hole: [45, 115] as const, // inside the hole of m3: still hits (holes are filled)
  empty: [190, 10] as const,
};
export const AREAS = { m0: 2000, m1: 2000, m2: 2000, m3: 2100, overlap: 400 };

export const DRAWING_NAMES = [
  "boul_neutl_fd_20170101_0330.jpg",
  "boul_neutl_fd_20170102_0445.jpg", // already annotated in the fixture
  "boul_neutl_fd_20240101_0945.jpg",
];

function pythonCommand(): { cmd: string; pre: string[] } {
  const venv =
    process.platform === "win32"
      ? join(REPO, ".venv", "Scripts", "python.exe")
      : join(REPO, ".venv", "bin", "python");
  if (existsSync(venv)) return { cmd: venv, pre: [] };
  return { cmd: "uv", pre: ["run", "--extra", "gui", "python"] };
}

function freePort(): Promise<number> {
  return new Promise((res, rej) => {
    const s = createServer();
    s.once("error", rej);
    s.listen(0, "127.0.0.1", () => {
      const port = (s.address() as { port: number }).port;
      s.close(() => res(port));
    });
  });
}

export interface Dataset {
  root: string;
  drawings: string;
  sam_masks: string;
  save_dir: string;
  min_area: number;
  max_area: number;
}

export interface App {
  url: string;
  dataset: Dataset;
  /** Stop the server (keeps the files). */
  stop(): Promise<void>;
  /** Start a fresh server on the same files (resume tests). */
  restart(): Promise<void>;
  /** A path under the save dir. */
  saved(...parts: string[]): string;
}

export interface StartOptions {
  /** Real-size drawings (3010x2296, 3300x2550) with 90 masks each, for performance tests. */
  large?: boolean;
}

function buildDataset(large = false): Dataset {
  const root = mkdtempSync(join(tmpdir(), "chasm-e2e-"));
  const py = pythonCommand();
  const script = large
    ? join(REPO, "web", "e2e", "fixtures", "large_dataset.py")
    : join(REPO, "tests", "gui_dataset.py");
  const out = execFileSync(py.cmd, [...py.pre, script, root], {
    cwd: REPO,
    encoding: "utf8",
  });
  const info = JSON.parse(out.trim().split("\n").pop()!) as Omit<Dataset, "root">;
  return { root, ...info };
}

async function waitForServer(url: string, proc: ChildProcess, log: () => string) {
  const deadline = Date.now() + 90_000;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) throw new Error(`chasm gui exited early:\n${log()}`);
    try {
      const r = await fetch(`${url}api/session`);
      if (r.ok) return;
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`chasm gui did not start within 60s:\n${log()}`);
}

function kill(proc: ChildProcess): Promise<void> {
  return new Promise((res) => {
    if (proc.exitCode !== null) return res();
    proc.once("exit", () => res());
    proc.kill();
    setTimeout(() => {
      if (proc.exitCode === null) proc.kill("SIGKILL");
    }, 4000);
  });
}

export async function startApp(prepare?: (d: Dataset) => void, opts: StartOptions = {}): Promise<App> {
  const dataset = buildDataset(opts.large);
  prepare?.(dataset);
  let proc: ChildProcess | null = null;
  let url = "";
  let logs = "";

  async function start() {
    const port = await freePort();
    url = `http://127.0.0.1:${port}/`;
    const py = pythonCommand();
    proc = spawn(
      py.cmd,
      [
        ...py.pre,
        "-c",
        "from chasm.cli import app; app()",
        "gui",
        "--drawings", dataset.drawings,
        "--sam-masks", dataset.sam_masks,
        "--save-dir", dataset.save_dir,
        "--port", String(port),
        "--no-browser",
        "--min-area", String(dataset.min_area),
        "--max-area", String(dataset.max_area),
      ],
      { cwd: REPO, stdio: ["ignore", "pipe", "pipe"] },
    );
    logs = "";
    proc.stdout?.on("data", (d) => (logs += String(d)));
    proc.stderr?.on("data", (d) => (logs += String(d)));
    await waitForServer(url, proc, () => logs);
  }

  await start();
  return {
    get url() {
      return url;
    },
    dataset,
    async stop() {
      if (proc) await kill(proc);
      proc = null;
    },
    async restart() {
      if (proc) await kill(proc);
      await start();
    },
    saved: (...parts: string[]) => join(dataset.save_dir, ...parts),
  } as App;
}

export function cleanup(app: App) {
  rmSync(app.dataset.root, { recursive: true, force: true });
}

export type UiMode = "modern" | "classic";

export const test = base.extend<{ app: App; appPage: Page; uiMode: UiMode }>({
  uiMode: ["classic", { option: true }],
  // eslint-disable-next-line no-empty-pattern
  app: async ({}, use) => {
    const app = await startApp();
    try {
      await use(app);
    } finally {
      await app.stop();
      cleanup(app);
    }
  },
  appPage: async ({ page, app, uiMode }, use) => {
    await page.goto(`${app.url}?ui=${uiMode}`); // ?ui= forces the mode, independent of localStorage
    await use(page);
  },
});

/** A server on the real-size dataset. Building it takes ~20 s, so use it from a describe-level beforeAll. */
export async function startLargeApp(): Promise<App> {
  return startApp(undefined, { large: true });
}

export { expect };

// ---------------- page helpers ----------------

/** The ID field: the modern label is "ID", the classic (Tk) one "ID:". */
export const idField = (page: Page): Locator => page.getByLabel(/^ID:?$/);

export const canvas = (page: Page): Locator => page.getByTestId("canvas");
export const info = (page: Page): Locator => page.getByTestId("info");
export const nextButton = (page: Page) => page.getByRole("button", { name: "Next Drawing" });
export const previousButton = (page: Page) => page.getByRole("button", { name: "Previous Drawing" });

/** Press "Next Drawing" and wait for a canvas. */
export async function loadFirst(page: Page) {
  await nextButton(page).click();
  await canvas(page).waitFor();
}

/** Click a point given in display pixels (the fixture is at scale 1, so these are image pixels). */
export async function clickDisplay(page: Page, x: number, y: number, opts: { zoom?: { z: number; ax: number; ay: number } } = {}) {
  const box = await canvas(page).boundingBox();
  if (!box) throw new Error("canvas has no box");
  let sx = x;
  let sy = y;
  if (opts.zoom) {
    const { z, ax, ay } = opts.zoom; // view transform: screen = z * display + anchor * (1 - z)
    sx = z * x + ax * (1 - z);
    sy = z * y + ay * (1 - z);
  }
  await page.mouse.click(box.x + (sx * box.width) / W, box.y + (sy * box.height) / H);
}

/** Composite of the stage's layers (image, masks, overlay) at display resolution, as a 2D context. */
export const COMPOSITE = `(() => {
  const layers = [...document.querySelectorAll('[data-testid="canvas"] canvas')];
  const out = document.createElement("canvas");
  out.width = %W%*4; out.height = %H%*4;
  const ctx = out.getContext("2d");
  for (const l of layers) ctx.drawImage(l, 0, 0, %W%*4, %H%*4);
  return ctx;
})()`.replace(/%W%/g, String(W)).replace(/%H%/g, String(H));

/** RGBA of one canvas pixel in canvas (display) coordinates. */
export async function pixel(page: Page, x: number, y: number): Promise<[number, number, number, number]> {
  return page.evaluate(
    ([px, py, src]) => {
      const ctx = (0, eval)(src) as CanvasRenderingContext2D;
      const d = ctx.getImageData(px! * 4 + 2, py! * 4 + 2, 1, 1).data;
      return [d[0]!, d[1]!, d[2]!, d[3]!] as [number, number, number, number];
    },
    [x, y, COMPOSITE] as const,
  );
}

/** True when any pixel in the canvas region (display coords) satisfies the colour test. */
export async function findPixel(
  page: Page,
  region: { x: number; y: number; w: number; h: number },
  test: "red" | "white",
): Promise<boolean> {
  return page.evaluate(
    ([r, kind, src]) => {
      const ctx = (0, eval)(src) as CanvasRenderingContext2D;
      const d = ctx.getImageData(r.x * 4, r.y * 4, r.w * 4, r.h * 4).data;
      for (let i = 0; i < d.length; i += 4) {
        const [R, G, B] = [d[i]!, d[i + 1]!, d[i + 2]!];
        if (kind === "red" ? R > 200 && G < 70 && B < 70 : R > 235 && G > 235 && B > 235) return true;
      }
      return false;
    },
    [region, test, COMPOSITE] as const,
  );
}

/** Wait until the drawing image has been painted onto the canvas (async image load). */
export async function imageReady(page: Page) {
  await expect.poll(async () => (await pixel(page, 150, 20))[3]).toBeGreaterThan(0);
}

export const isRed = ([r, g, b]: number[]) => r! > 200 && g! < 70 && b! < 70;
export const isWhite = ([r, g, b]: number[]) => r! > 235 && g! > 235 && b! > 235;

/** Fill the form and add the currently selected mask as a coronal hole. */
export async function saveHole(page: Page, opts: { id?: string; trueChs?: string } = {}) {
  if (opts.id !== undefined) await idField(page).fill(opts.id);
  if (opts.trueChs !== undefined) await page.getByLabel("True CHs").fill(opts.trueChs);
  await page.getByRole("button", { name: "Save Coronal Hole" }).click();
}

export function readJson(path: string): unknown {
  return JSON.parse(readFileSync(path, "utf8"));
}

export { existsSync };
