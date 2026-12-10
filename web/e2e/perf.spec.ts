import { test as base, expect, type CDPSession, type Page } from "@playwright/test";
import { cleanup, startLargeApp, type App } from "./support";

// Pointer-movement cost on real-size drawings (the "pointer drags slowly" report).
// Numbers are printed so before/after can be compared; assertions use generous budgets.

interface Sweep {
  frames: number[];
  longTasks: number[];
  paints: number;
  scriptMsPerMove: number;
  layoutMsPerMove: number;
  moves: number;
}

async function loadLarge(page: Page, app: App) {
  await page.goto(`${app.url}?ui=classic`);
  await page.getByRole("button", { name: "Next Drawing" }).click();
  await page.getByTestId("canvas").waitFor();
  await expect.poll(async () => page.evaluate(() => {
    const c = document.querySelector<HTMLCanvasElement>('[data-testid="canvas"] canvas')!;
    return c.getContext("2d")!.getImageData(5, 5, 1, 1).data[3];
  }), { timeout: 30_000 }).toBeGreaterThan(0);
}

async function instrument(page: Page) {
  await page.evaluate(() => {
    const w = window as unknown as Record<string, unknown>;
    const frames: number[] = [];
    const longTasks: number[] = [];
    const counters = { paints: 0 };
    const proto = CanvasRenderingContext2D.prototype;
    for (const name of ["drawImage", "fill", "stroke"] as const) {
      const orig = proto[name] as (...a: unknown[]) => void;
      (proto as unknown as Record<string, unknown>)[name] = function (this: unknown, ...a: unknown[]) {
        if (name === "drawImage") counters.paints++;
        return orig.apply(this, a);
      };
    }
    let last = performance.now();
    let on = true;
    const tick = (t: number) => {
      frames.push(t - last);
      last = t;
      if (on) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
    new PerformanceObserver((l) => l.getEntries().forEach((e) => longTasks.push(e.duration))).observe({ entryTypes: ["longtask"] });
    w.__perf = { frames, longTasks, counters, stop: () => (on = false) };
  });
}

async function cdpMetrics(cdp: CDPSession) {
  const { metrics } = await cdp.send("Performance.getMetrics");
  const get = (n: string) => metrics.find((m) => m.name === n)?.value ?? 0;
  return { script: get("ScriptDuration") * 1000, layout: get("LayoutDuration") * 1000 };
}

async function sweep(page: Page, cdp: CDPSession, opts: { down: boolean; moves: number }): Promise<Sweep> {
  const box = (await page.getByTestId("canvas").boundingBox())!;
  await instrument(page);
  await page.waitForTimeout(300);
  const before = await cdpMetrics(cdp);
  const start = { x: box.x + box.width * 0.1, y: box.y + box.height * 0.1 };
  await page.mouse.move(start.x, start.y);
  if (opts.down) await page.mouse.down();
  for (let i = 0; i < opts.moves; i++) {
    const t = i / opts.moves;
    await page.mouse.move(
      box.x + box.width * (0.1 + 0.8 * t),
      box.y + box.height * (0.5 + 0.4 * Math.sin(t * 24)),
    );
  }
  if (opts.down) await page.mouse.up();
  await page.waitForTimeout(150);
  const after = await cdpMetrics(cdp);
  const data = await page.evaluate(() => {
    const p = (window as unknown as { __perf: { frames: number[]; longTasks: number[]; counters: { paints: number }; stop(): void } }).__perf;
    p.stop();
    return { frames: p.frames.slice(2), longTasks: p.longTasks, paints: p.counters.paints };
  });
  return {
    ...data,
    moves: opts.moves,
    scriptMsPerMove: (after.script - before.script) / opts.moves,
    layoutMsPerMove: (after.layout - before.layout) / opts.moves,
  };
}

const pct = (xs: number[], p: number) => {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(s.length * p))] ?? 0;
};
function expectSmooth(s: Sweep) {
  // generous budgets (the 6x-throttled run stays far below them): a repaint per move or a 30 ms handler would not
  expect(s.paints, "no image repaint while the pointer moves").toBe(0);
  expect(pct(s.frames, 0.95), "p95 frame time").toBeLessThan(34);
  expect(s.scriptMsPerMove, "script ms per pointer move").toBeLessThan(2 * Math.max(THROTTLE, 1));
}
const report = (label: string, s: Sweep) =>
  console.log(
    `[perf x${THROTTLE}] ${label}: frames=${s.frames.length} p50=${pct(s.frames, 0.5).toFixed(1)}ms p95=${pct(s.frames, 0.95).toFixed(1)}ms ` +
      `max=${Math.max(...s.frames).toFixed(1)}ms longTasks=${s.longTasks.length} (max ${Math.max(0, ...s.longTasks).toFixed(0)}ms) ` +
      `canvasPaints=${s.paints} scriptPerMove=${s.scriptMsPerMove.toFixed(3)}ms layoutPerMove=${s.layoutMsPerMove.toFixed(3)}ms`,
  );

const THROTTLE = Number(process.env.PERF_THROTTLE ?? 1); // e.g. PERF_THROTTLE=6 emulates a slower CPU
let app: App;
base.beforeAll(async () => {
  base.setTimeout(180_000);
  app = await startLargeApp();
});
base.afterAll(async () => {
  await app?.stop();
  if (app) cleanup(app);
});

for (const dpr of [1, 2]) {
  base.describe(`pointer movement on real-size drawings, dpr ${dpr}`, () => {
    base.use({ deviceScaleFactor: dpr, viewport: { width: 1440, height: 900 } });

    base(`PERF hover sweep (dpr ${dpr})`, async ({ page }) => {
      base.setTimeout(120_000);
      await loadLarge(page, app);
      const cdp = await page.context().newCDPSession(page);
      await cdp.send("Performance.enable");
      if (THROTTLE > 1) await cdp.send("Emulation.setCPUThrottlingRate", { rate: THROTTLE });
      const s = await sweep(page, cdp, { down: false, moves: 300 });
      report(`hover dpr${dpr}`, s);
      expectSmooth(s);
    });

    base(`PERF drag sweep (dpr ${dpr})`, async ({ page }) => {
      base.setTimeout(120_000);
      await loadLarge(page, app);
      const cdp = await page.context().newCDPSession(page);
      await cdp.send("Performance.enable");
      if (THROTTLE > 1) await cdp.send("Emulation.setCPUThrottlingRate", { rate: THROTTLE });
      const s = await sweep(page, cdp, { down: true, moves: 300 });
      report(`drag  dpr${dpr}`, s);
      expectSmooth(s);
    });
  });
}

// ---- cost of the actions around the pointer: click, D, Space, typing, save, Next ----
async function measureAction(page: Page, cdp: CDPSession, label: string, act: () => Promise<void>) {
  await page.evaluate(() => {
    const w = window as unknown as Record<string, unknown>;
    const long: number[] = [];
    new PerformanceObserver((l) => l.getEntries().forEach((e) => long.push(e.duration))).observe({ entryTypes: ["longtask"] });
    w.__long = long;
    w.__t = performance.now();
  });
  await cdp.send("Performance.getMetrics"); // warm
  const a = await cdp.send("Performance.getMetrics");
  await act();
  // wait for the next two frames so the paint is included
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const b = await cdp.send("Performance.getMetrics");
  const g = (m: typeof a, n: string) => m.metrics.find((x) => x.name === n)?.value ?? 0;
  const long = await page.evaluate(() => (window as unknown as { __long: number[] }).__long);
  console.log(
    `[perf x${THROTTLE}] action ${label}: task=${((g(b, "TaskDuration") - g(a, "TaskDuration")) * 1000).toFixed(0)}ms ` +
      `script=${((g(b, "ScriptDuration") - g(a, "ScriptDuration")) * 1000).toFixed(0)}ms ` +
      `layout=${((g(b, "LayoutDuration") - g(a, "LayoutDuration")) * 1000).toFixed(0)}ms longTasks=${long.map((x) => x.toFixed(0)).join(",") || "-"}`,
  );
}

for (const dpr of [1, 2]) {
  base.describe(`interaction cost on real-size drawings, dpr ${dpr}`, () => {
    base.use({ deviceScaleFactor: dpr, viewport: { width: 1440, height: 900 } });
    base(`PERF actions (dpr ${dpr})`, async ({ page }) => {
      base.setTimeout(120_000);
      await loadLarge(page, app);
      const cdp = await page.context().newCDPSession(page);
      await cdp.send("Performance.enable");
      if (THROTTLE > 1) await cdp.send("Emulation.setCPUThrottlingRate", { rate: THROTTLE });
      const box = (await page.getByTestId("canvas").boundingBox())!;
      const at = (fx: number, fy: number) => [box.x + box.width * fx, box.y + box.height * fy] as const;
      await measureAction(page, cdp, `click mask   dpr${dpr}`, async () => { await page.mouse.click(...at(0.15, 0.12)); });
      await measureAction(page, cdp, `press D      dpr${dpr}`, async () => { await page.keyboard.press("d"); });
      await measureAction(page, cdp, `press Space  dpr${dpr}`, async () => { await page.keyboard.press("Space"); });
      await page.mouse.click(...at(0.15, 0.12));
      await measureAction(page, cdp, `type in ID   dpr${dpr}`, async () => { await page.getByLabel(/^ID:?$/).pressSequentially("12"); });
      await measureAction(page, cdp, `Enter(save)  dpr${dpr}`, async () => { await page.mouse.click(...at(0.15, 0.12)); await page.keyboard.press("Enter"); });
      await measureAction(page, cdp, `Next drawing dpr${dpr}`, async () => {
        await page.getByLabel("True CHs:").fill("1");
        await page.getByRole("button", { name: "Next Drawing" }).click();
        await page.waitForFunction(() => document.title.includes("2 of") || document.title.includes("of 2"), null, { timeout: 60_000 }).catch(() => {});
      });
    });
  });
}
