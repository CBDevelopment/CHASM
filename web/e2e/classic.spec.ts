import { mkdirSync } from "node:fs";
import { join } from "node:path";
import {
  DRAWING_NAMES, POINTS, canvas, clickDisplay, expect, idField, imageReady, info, nextButton, previousButton, saveHole, test,
} from "./support";

const classicUrl = (app: { url: string }) => `${app.url}?ui=classic`;
const title = (page: import("@playwright/test").Page) => page.title();

test.describe("classic UI (Fig. 3 look)", () => {
  test("CLS-16 toggle switches live and persists across reload", async ({ page, app }) => {
    await page.goto(app.url); // no query, nothing stored: classic is the default
    await expect(page.locator("html")).toHaveAttribute("data-ui", "classic");
    await expect(page.getByRole("heading", { level: 1 })).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Switch to Modern UI" })).toBeVisible();
    await page.getByTestId("ui-toggle").click();
    await expect(page.locator("html")).toHaveAttribute("data-ui", "modern");
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await expect(page.getByTestId("ui-toggle")).toHaveText("Switch to Classic UI");
    await page.reload();
    await expect(page.locator("html")).toHaveAttribute("data-ui", "modern");
    await page.getByTestId("ui-toggle").click();
    await expect(page.locator("html")).toHaveAttribute("data-ui", "classic");
    await page.reload();
    await expect(page.locator("html")).toHaveAttribute("data-ui", "classic");
  });

  test("CLS-17 ?ui= forces a mode over the stored one", async ({ page, app }) => {
    await page.goto(app.url);
    await page.getByTestId("ui-toggle").click(); // stores modern
    await page.goto(`${app.url}?ui=classic`);
    await expect(page.locator("html")).toHaveAttribute("data-ui", "classic");
    await page.goto(app.url);
    await expect(page.locator("html")).toHaveAttribute("data-ui", "modern"); // forcing did not overwrite
  });

  test("CLS-25 the switch button is a visible raised button top-right that overlaps nothing", async ({ page, app }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto(classicUrl(app));
    await nextButton(page).click();
    await canvas(page).waitFor();
    const btn = page.getByRole("button", { name: "Switch to Modern UI" });
    await expect(btn).toBeVisible();
    const b = (await btn.boundingBox())!;
    expect(b.y).toBeLessThan(20);
    expect(1440 - (b.x + b.width)).toBeLessThan(24);
    expect(await btn.evaluate((e) => getComputedStyle(e).borderTopStyle)).toBe("outset");
    const h = (await page.getByText("Coronal Hole Masks", { exact: true }).boundingBox())!;
    expect(b.y + b.height).toBeLessThan(h.y); // above the heading, no overlap
    const before = (await page.getByRole("button", { name: "Next Drawing" }).boundingBox())!;
    await page.getByLabel("True CHs:").fill("1"); // content changes, layout stays put
    expect(await page.getByRole("button", { name: "Next Drawing" }).boundingBox()).toEqual(before);
    expect(await btn.boundingBox()).toEqual(b);
  });

  test("CLS-18 modern chrome is gone and the Tk labels are there", async ({ page, app }) => {
    await page.goto(classicUrl(app));
    await nextButton(page).click();
    await canvas(page).waitFor();
    await expect(page.getByRole("heading", { level: 1 })).toHaveCount(0);
    for (const id of ["status", "legend", "theme-toggle"]) await expect(page.getByTestId(id)).toHaveCount(0);
    await expect(page.getByLabel("Mask opacity")).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Zoom in" })).toHaveCount(0);
    await expect(page.getByText("Coronal Hole Masks", { exact: true })).toBeVisible();
    for (const name of ["Previous Drawing", "Next Drawing", "Save Coronal Hole", "Select for Merge", "Merge Selected Masks"]) {
      await expect(page.getByRole("button", { name })).toBeVisible();
    }
    await expect(page.getByRole("button", { name: "Subtract Selected Masks" })).toBeHidden();
    for (const l of ["True CHs:", "Saved CHs:", "ID:", "Confidence:", "Polarity:"]) {
      await expect(page.getByText(l, { exact: true })).toBeVisible();
    }
    await expect(page.getByLabel("No Coronal Holes")).toBeVisible();
    await expect(page.getByLabel("Flag Bad")).toBeVisible();
    await expect(page.getByText("Saved Coronal Holes", { exact: true })).toBeVisible();
    await expect(page.getByTestId("ui-toggle")).toHaveText("Switch to Modern UI");
  });

  test("CLS-19 flat Tk styling: grey window, raised buttons, white sunken inputs, square merge box", async ({ page, app }) => {
    await page.goto(classicUrl(app));
    await nextButton(page).click();
    await canvas(page).waitFor();
    const css = (sel: string, prop: string) => page.locator(sel).first().evaluate((e, p) => getComputedStyle(e).getPropertyValue(p), prop);
    expect(await css("body", "background-color")).toBe("rgb(240, 240, 240)");
    expect(await css('[data-testid="merge-list"]', "background-color")).toBe("rgb(211, 211, 211)");
    expect(await css(".c-saved", "background-color")).toBe("rgb(173, 216, 230)");
    expect(await css(".c-nav-btn", "border-top-style")).toBe("outset");
    expect(await css(".c-nav-btn", "border-top-width")).toBe("2px");
    expect(await css(".c-entry", "background-color")).toBe("rgb(255, 255, 255)");
    expect(await css(".c-nav-btn", "border-top-left-radius")).toBe("0px");
    const merge = (await page.getByTestId("merge-list").boundingBox())!;
    expect(merge.width).toBeCloseTo(260, -1);
    expect(merge.height).toBeCloseTo(255, -1);
  });

  test("CLS-20 flows work in classic: select, D, merge, save, Next/Previous, prompt; title carries k of N", async ({ page, app }) => {
    await page.goto(classicUrl(app));
    await nextButton(page).click();
    await canvas(page).waitFor();
    await expect.poll(() => title(page)).toBe(`CHASM - 1 of 3 ${DRAWING_NAMES[0]}`);

    await clickDisplay(page, ...POINTS.overlap);
    await expect(info(page)).toContainText("Mask 0 selected");
    await page.keyboard.press("d");
    await expect(info(page)).toContainText("Mask 1 selected");

    // merge two masks
    await clickDisplay(page, ...POINTS.m0Only);
    await page.getByRole("button", { name: "Select for Merge" }).click();
    await clickDisplay(page, ...POINTS.m1Only);
    await page.getByRole("button", { name: "Select for Merge" }).click();
    await page.getByRole("button", { name: "Merge Selected Masks" }).click();
    await clickDisplay(page, ...POINTS.overlap);
    await expect(info(page)).toHaveText(/Mask d\d+ selected: Area=3600/);

    // save a hole; the title shows the unsaved mark until Next saves
    await clickDisplay(page, ...POINTS.m2);
    await saveHole(page, { id: "63", trueChs: "1" });
    await expect(page.getByTestId("saved-list")).toContainText("ID: 63, Polarity: +, Confidence: 3, Flagged Bad: False");
    await expect.poll(() => title(page)).toBe(`CHASM - 1 of 3 ${DRAWING_NAMES[0]} *`);
    await nextButton(page).click();
    await expect.poll(() => title(page)).toBe(`CHASM - 3 of 3 ${DRAWING_NAMES[2]}`);

    // validation prompt on a drawing with nothing saved
    await nextButton(page).click();
    await expect(page.getByRole("dialog")).toBeVisible();
    await page.getByRole("button", { name: "Cancel" }).click();

    // Previous goes back to the annotated one and shows its saved hole
    await previousButton(page).click();
    await expect.poll(() => title(page)).toBe(`CHASM - 2 of 3 ${DRAWING_NAMES[1]}`);
    await expect(page.getByTestId("saved-list")).toContainText("ID: 87, Polarity: -, Confidence: 3, Flagged Bad: False");
    await expect(idField(page)).toBeVisible();
  });

  test("CLS-21 the selected mask shows as a solid blue shape in the 70x50 box", async ({ page, app }) => {
    await page.goto(classicUrl(app));
    await nextButton(page).click();
    await canvas(page).waitFor();
    const box = page.getByTestId("selected-thumb");
    expect((await box.boundingBox())!.width).toBeCloseTo(70, 0);
    expect((await box.boundingBox())!.height).toBeCloseTo(50, 0);
    await clickDisplay(page, ...POINTS.m2);
    const blue = await box.locator("canvas").evaluate((c: HTMLCanvasElement) => {
      const d = c.getContext("2d")!.getImageData(c.width / 2, c.height / 2, 1, 1).data;
      return [d[0], d[1], d[2]];
    });
    expect(blue).toEqual([0, 0, 255]);
  });

  test("CLS-22 screenshot at 1440x900 for comparison with the figure", async ({ page, app }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto(classicUrl(app));
    await nextButton(page).click();
    await canvas(page).waitFor();
    await imageReady(page);
    await clickDisplay(page, ...POINTS.m2);
    await page.getByLabel("Confidence:").selectOption("2");
    await page.getByLabel("Polarity:").selectOption("-");
    await saveHole(page, { id: "63", trueChs: "3" });
    await page.getByLabel("True CHs:").fill("3");
    await clickDisplay(page, ...POINTS.m0Only);
    await page.mouse.move(5, 895); // keep the pointer off the buttons
    const dir = join(import.meta.dirname, "screenshots");
    mkdirSync(dir, { recursive: true });
    await page.screenshot({ path: join(dir, "classic.png") });
  });
});
