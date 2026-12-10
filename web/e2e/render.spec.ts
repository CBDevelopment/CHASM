import { maskColor } from "../src/lib/colors";
import { POINTS, canvas, clickDisplay, expect, imageReady, loadFirst, pixel, test } from "./support";

test.describe("rendering", () => {
  test.beforeEach(async ({ appPage: page }) => {
    await loadFirst(page);
    await imageReady(page);
  });

  test("SEL-01 hidden masks show the drawing underneath", async ({ appPage: page }) => {
    const shown = await pixel(page, ...POINTS.m2);
    await clickDisplay(page, ...POINTS.empty);
    await expect(canvas(page)).toHaveAttribute("data-show-masks", "false");
    const hidden = await pixel(page, ...POINTS.m2);
    expect(hidden).not.toEqual(shown);
  });

  test("SEL-10 colours do not reshuffle on space", async ({ appPage: page }) => {
    const before = await pixel(page, ...POINTS.m2);
    await clickDisplay(page, ...POINTS.m2);
    await page.keyboard.press("Space");
    await expect(canvas(page)).toHaveAttribute("data-show-masks", "true");
    expect(await pixel(page, ...POINTS.m2)).toEqual(before);
  });

  test("RND-01 fills are a 50% blend of the mask colour over the drawing; no opacity slider", async ({ appPage: page }) => {
    await expect(page.getByLabel("Mask opacity")).toHaveCount(0);
    await expect(page.getByRole("slider")).toHaveCount(0);
    const filled = await pixel(page, ...POINTS.m0Only);
    await clickDisplay(page, ...POINTS.empty); // hides the masks: the drawing alone
    await expect(canvas(page)).toHaveAttribute("data-show-masks", "false");
    const paper = await pixel(page, ...POINTS.m0Only);
    const c = maskColor("m0");
    const rgb = [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
    for (let i = 0; i < 3; i++) {
      expect(Math.abs(filled[i]! - (0.5 * rgb[i]! + 0.5 * paper[i]!))).toBeLessThanOrEqual(4);
    }
    expect(filled).not.toEqual(paper); // and the drawing is still readable through it
  });
});
