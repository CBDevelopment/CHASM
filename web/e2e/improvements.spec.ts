import {
  POINTS, canvas, clickDisplay, expect, findPixel, imageReady, info, loadFirst, nextButton, pixel, saveHole, test,
  DRAWING_NAMES,
} from "./support";

test.describe("improvements", () => {
  test("IMP-01 legend lists four shortcuts", async ({ appPage: page }) => {
    const legend = page.getByTestId("legend");
    for (const k of ["D", "M", "S", "Space"]) await expect(legend.getByText(k, { exact: true })).toBeVisible();
  });

  test("IMP-02 status bar", async ({ appPage: page }) => {
    await loadFirst(page);
    await expect(page.getByTestId("progress")).toHaveText("1 of 3");
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[0]!);
    await expect(page.getByTestId("save-dot")).toHaveAttribute("aria-label", "not annotated yet");
    await expect(page.getByTestId("save-state")).toHaveText("Not annotated yet");
    await page.getByLabel("No Coronal Holes").check();
    await expect(page.getByTestId("save-state")).toHaveText("Unsaved changes");
  });

  test("IMP-03 row click highlights mask", async ({ appPage: page }) => {
    await loadFirst(page);
    await imageReady(page);
    await clickDisplay(page, ...POINTS.m2);
    await saveHole(page, { id: "1", trueChs: "1" });
    const row = page.getByTestId("saved-list").getByRole("listitem");
    await row.click();
    await expect(row).toHaveClass(/active/);
    await row.click();
    await expect(row).not.toHaveClass(/active/);
  });

  test("IMP-04 toast on save", async ({ appPage: page }) => {
    await loadFirst(page);
    await clickDisplay(page, ...POINTS.m2);
    await saveHole(page, { id: "1", trueChs: "1" });
    await expect(page.getByTestId("toast")).toHaveText("Coronal hole saved.");
  });

  test("IMP-05 selected outline is one plain red line (no halo)", async ({ appPage: page }) => {
    await loadFirst(page);
    await imageReady(page);
    await clickDisplay(page, ...POINTS.m2);
    await expect(canvas(page)).toHaveAttribute("data-selected", "m2");
    const region = { x: 94, y: 95, w: 12, h: 10 };
    await expect.poll(() => findPixel(page, region, "red")).toBe(true);
    // the overlay layer holds only the outline: every solid pixel on it is red
    const other = await page.evaluate(() => {
      const o = document.querySelectorAll<HTMLCanvasElement>('[data-testid="canvas"] canvas')[2]!;
      const d = o.getContext("2d")!.getImageData(0, 0, o.width, o.height).data;
      let n = 0;
      for (let i = 0; i < d.length; i += 4) if (d[i + 3]! > 128 && !(d[i]! > 200 && d[i + 1]! < 60 && d[i + 2]! < 60)) n++;
      return n;
    });
    expect(other).toBe(0);
  });

  test("IMP-06 confirm before discarding unsaved selections", async ({ appPage: page }) => {
    await loadFirst(page);
    await nextButton(page).click();
    await expect(page.getByRole("dialog", { name: "Nothing saved for this drawing" })).toBeVisible();
    await page.getByRole("button", { name: "Cancel" }).click();
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[0]!);
  });

  test("IMP-07 zoom then click selects the correct mask", async ({ appPage: page }) => {
    await loadFirst(page);
    await imageReady(page);
    await page.getByRole("button", { name: "Zoom in" }).click();
    await expect(canvas(page)).toHaveAttribute("data-zoom", "1.5");
    // zoom is about the canvas centre (100, 75) at 200x150 display px
    await clickDisplay(page, ...POINTS.m2, { zoom: { z: 1.5, ax: 100, ay: 75 } });
    await expect(info(page)).toContainText("Mask 2 selected");
    await page.getByRole("button", { name: "Reset zoom" }).click();
    await expect(canvas(page)).toHaveAttribute("data-zoom", "1");
  });

  test("IMP-08 dark theme toggle", async ({ appPage: page }) => {
    const bg = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
    const light = await bg();
    await page.getByTestId("theme-toggle").click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    expect(await bg()).not.toBe(light);
  });

  test("IMP-10 keyboard next", async ({ appPage: page }) => {
    await loadFirst(page);
    await page.keyboard.press("n");
    await expect(page.getByRole("dialog")).toBeVisible();
  });

  test("IMP-10 Enter saves the selected mask", async ({ appPage: page }) => {
    await loadFirst(page);
    await clickDisplay(page, ...POINTS.m2);
    await page.keyboard.press("Enter");
    await expect(page.getByTestId("saved-count")).toHaveValue("1");
  });

  test("IMP-09 pixel check helper sanity", async ({ appPage: page }) => {
    await loadFirst(page);
    await imageReady(page);
    expect((await pixel(page, ...POINTS.m2))[3]).toBe(255);
  });
});
