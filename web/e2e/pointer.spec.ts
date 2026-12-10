import { test as base, expect, type Page } from "@playwright/test";
import { maskColor } from "../src/lib/colors";
import { cleanup, startLargeApp, type App } from "./support";

// Classic mode on real-size drawings: native drag, text selection, cursor style and click -> mask
// mapping at dpr 1 and 2, at several scroll positions (the "pointer drags weirdly" report).

const COLS = 10; // large_dataset.py grid: mask i sits at column i%10, row floor(i/10)
const ROWS = 9;

let app: App;
base.beforeAll(async () => {
  base.setTimeout(180_000);
  app = await startLargeApp();
});
base.afterAll(async () => {
  await app?.stop();
  if (app) cleanup(app);
});

async function open(page: Page) {
  await page.goto(`${app.url}?ui=classic`);
  await page.getByRole("button", { name: "Next Drawing" }).click();
  await page.getByTestId("canvas").waitFor();
  await expect.poll(() => page.evaluate(() =>
    [...document.querySelectorAll<HTMLCanvasElement>('[data-testid="canvas"] canvas')]
      .every((c) => c.width > 1)), { timeout: 30_000 }).toBe(true);
  await page.waitForTimeout(500); // image decode + first paint
}

for (const dpr of [1, 2]) {
  base.describe(`classic pointer behaviour on a large drawing, dpr ${dpr}`, () => {
    base.use({ deviceScaleFactor: dpr, viewport: { width: 1440, height: 900 } });

    base(`CLS-24 no native drag, no selection, plain arrow cursor (dpr ${dpr})`, async ({ page }) => {
      base.setTimeout(120_000);
      await open(page);
      await page.evaluate(() => {
        const w = window as unknown as { __ev: Record<string, number> };
        w.__ev = { dragstart: 0, selectstart: 0, selectstartPrevented: 0 };
        document.addEventListener("dragstart", () => w.__ev.dragstart!++, true);
        document.addEventListener("selectstart", (e) => { w.__ev.selectstart!++; if (e.defaultPrevented) w.__ev.selectstartPrevented!++; });
      });
      const stage = page.getByTestId("canvas");
      const box = (await stage.boundingBox())!;
      const info = await page.evaluate(() => {
        const s = document.querySelector<HTMLElement>('[data-testid="canvas"]')!;
        const cs = getComputedStyle(s);
        return {
          cursor: cs.cursor,
          userSelect: cs.userSelect,
          draggable: s.getAttribute("draggable"),
          layers: [...s.querySelectorAll("canvas")].map((c) => ({ d: c.getAttribute("draggable"), pe: getComputedStyle(c).pointerEvents })),
          appSelect: getComputedStyle(document.querySelector(".app")!).userSelect,
          zoom: s.getAttribute("data-zoom"),
        };
      });
      expect(info.cursor).toBe("default");
      expect(info.userSelect).toBe("none");
      expect(info.draggable).toBe("false");
      expect(info.layers).toHaveLength(3);
      for (const l of info.layers) expect(l).toEqual({ d: "false", pe: "none" });
      expect(info.appSelect).toBe("none");

      // press on the canvas and sweep across it, down over the merge box and the buttons, then release
      await page.mouse.move(box.x + box.width * 0.3, box.y + box.height * 0.4);
      await page.mouse.down();
      await page.mouse.move(box.x + box.width * 0.55, box.y + box.height + 150, { steps: 30 });
      const during = await page.evaluate(() => ({
        selection: window.getSelection()?.toString() ?? "",
        ev: (window as unknown as { __ev: Record<string, number> }).__ev,
        cursor: getComputedStyle(document.querySelector('[data-testid="canvas"]')!).cursor,
        zoom: document.querySelector('[data-testid="canvas"]')!.getAttribute("data-zoom"),
      }));
      await page.mouse.up();
      expect(during.selection).toBe("");
      expect(during.ev.dragstart).toBe(0);
      expect(during.cursor).toBe("default");
      expect(during.zoom).toBe("1"); // a drag never pans or zooms in classic
      // pressing in the blank area beside the canvas and sweeping across it must not select text either
      await page.mouse.move(box.x + box.width + 14, box.y + 30);
      await page.mouse.down();
      await page.mouse.move(box.x + box.width * 0.2, box.y + box.height + 130, { steps: 30 });
      expect(await page.evaluate(() => window.getSelection()?.toString() ?? "")).toBe("");
      await page.mouse.up();
      // wheel over the canvas scrolls the page, it never zooms
      await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
      await page.mouse.wheel(0, -300);
      expect(await stage.getAttribute("data-zoom")).toBe("1");
    });

    for (const scrollY of [0, 120, 400]) {
      base(`SEL-02 clicking a mask centre selects that exact mask, scrollY ${scrollY} (dpr ${dpr})`, async ({ page }) => {
        base.setTimeout(120_000);
        await page.setViewportSize({ width: 1440, height: 520 }); // short window: the page scrolls
        await open(page);
        await page.evaluate((y) => window.scrollTo(0, y), scrollY);
        const probes: [number, number][] = [[0, 0], [4, 3], [9, 8], [7, 1], [2, 6]];
        for (const [col, row] of probes) {
          await page.evaluate((y) => window.scrollTo(0, y), scrollY);
          const box = (await page.getByTestId("canvas").boundingBox())!;
          const x = box.x + (box.width * (col + 0.5)) / COLS;
          const y = box.y + (box.height * (row + 0.5)) / ROWS;
          if (y < 0 || y > 520) continue; // scrolled out of view: not clickable
          await page.mouse.click(x, y);
          await expect(page.getByTestId("canvas")).toHaveAttribute("data-selected", `m${row * COLS + col}`);
        }
      });
    }

    for (const ui of ["classic", "modern"] as const) {
      base(`CLS-26 outline width is the same for a light and a dark mask fill, ${ui} (dpr ${dpr})`, async ({ page }) => {
        base.setTimeout(120_000);
        await page.goto(`${app.url}?ui=${ui}`);
        await page.getByRole("button", { name: "Next Drawing" }).click();
        await page.getByTestId("canvas").waitFor();
        await expect.poll(() => page.evaluate(() => document.querySelector<HTMLCanvasElement>('[data-testid="canvas"] canvas')!.width > 1)).toBe(true);
        await page.waitForTimeout(500);
        // colours are seeded by mask index: take a column-0 mask with the lightest and the darkest fill
        const lum = (c: string) => 0.299 * parseInt(c.slice(1, 3), 16) + 0.587 * parseInt(c.slice(3, 5), 16) + 0.114 * parseInt(c.slice(5, 7), 16);
        const col0 = Array.from({ length: ROWS }, (_, r) => r * COLS).sort((a, b) => lum(maskColor(`m${a}`)) - lum(maskColor(`m${b}`)));
        const dark = col0[0]!;
        const light = col0[col0.length - 1]!;
        expect(lum(maskColor(`m${light}`)) - lum(maskColor(`m${dark}`))).toBeGreaterThan(60);

        const runOf = async (idx: number) => {
          const box = (await page.getByTestId("canvas").boundingBox())!;
          const row = Math.floor(idx / COLS);
          await page.mouse.click(box.x + box.width * 0.5 / COLS, box.y + (box.height * (row + 0.5)) / ROWS);
          await expect(page.getByTestId("canvas")).toHaveAttribute("data-selected", `m${idx}`);
          await expect(page.getByTestId("canvas")).toHaveAttribute("data-show-masks", "false");
          await page.waitForTimeout(150);
          // scan the overlay layer along the mask's centre row: lengths of the first opaque run (all outline layers)
          // and of the red core inside it
          return page.evaluate((r) => {
            const layers = document.querySelectorAll<HTMLCanvasElement>('[data-testid="canvas"] canvas');
            const o = layers[2]!;
            const y = Math.round(((r + 0.5) / 9) * o.height);
            const d = o.getContext("2d")!.getImageData(0, y, o.width, 1).data;
            let start = -1, end = -1, red = 0, dark = 0;
            for (let x = 0; x < o.width; x++) {
              const a = d[x * 4 + 3]!;
              if (a > 128 && start < 0) start = x;
              if (start >= 0 && end < 0) {
                if (a <= 128) end = x;
                else if (d[x * 4]! < 70 && d[x * 4 + 1]! < 70 && d[x * 4 + 2]! < 70) dark++;
                else if (d[x * 4]! > 200 && d[x * 4 + 1]! < 60 && d[x * 4 + 2]! < 60) red++;
              }
              if (end >= 0) break;
            }
            return { total: end - start, red, dark, scale: o.width / layers[2]!.getBoundingClientRect().width };
          }, row);
        };
        const a = await runOf(dark);
        await page.keyboard.press("s"); // show all masks again so the next click is a fresh selection
        const b = await runOf(light);
        const cssW = 2; // one plain red line in both modes
        for (const r of [a, b]) {
          expect(r.red).toBeGreaterThan(0);
          expect(r.dark, "no halo or dark edge").toBe(0);
          expect(r.total).toBeGreaterThan(cssW * r.scale * 0.6);
          expect(r.total).toBeLessThan(cssW * r.scale * 1.6 + 2);
        }
        expect(Math.abs(a.total - b.total)).toBeLessThanOrEqual(Math.max(2, a.scale * 1));
        expect(Math.abs(a.red - b.red)).toBeLessThanOrEqual(Math.max(2, a.scale * 1));
      });
    }
  });
}
