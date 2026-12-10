import { AREAS, POINTS, canvas, clickDisplay, expect, findPixel, imageReady, info, loadFirst, test } from "./support";

test.describe("selection", () => {
  test.beforeEach(async ({ appPage: page }) => {
    await loadFirst(page);
    await imageReady(page);
  });

  test("SEL-01 masks vanish after click", async ({ appPage: page }) => {
    await expect(canvas(page)).toHaveAttribute("data-show-masks", "true");
    await clickDisplay(page, ...POINTS.m2);
    await expect(canvas(page)).toHaveAttribute("data-show-masks", "false");
  });

  test("SCR-19/SEL-05 info label shows area", async ({ appPage: page }) => {
    await expect(info(page)).toHaveText("Click on a mask to select it.");
    await clickDisplay(page, ...POINTS.m2);
    await expect(info(page)).toHaveText(`Mask 2 selected: Area=${AREAS.m2}`);
  });

  test("SEL-03 click in the overlap selects the bottom-most mask", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.overlap);
    await expect(info(page)).toContainText("Mask 0 selected");
  });

  test("SEL-04 selected mask outline is red", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.m2);
    // m2 spans x 100..150, y 80..120; look along its left edge.
    await expect.poll(() => findPixel(page, { x: 97, y: 95, w: 8, h: 10 }, "red")).toBe(true);
  });

  test("SEL-07 d cycles overlapping masks", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.overlap);
    await expect(info(page)).toContainText("Mask 0 selected");
    await page.keyboard.press("d");
    await expect(info(page)).toContainText("Mask 1 selected");
    await page.keyboard.press("d");
    await expect(info(page)).toContainText("Mask 0 selected");
  });

  test("SEL-06 click on empty area clears the selection", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.m2);
    await clickDisplay(page, ...POINTS.empty);
    await expect(info(page)).toHaveText("None");
  });

  test("SEL-10 space shows all masks again", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.m2);
    await page.keyboard.press("Space");
    await expect(canvas(page)).toHaveAttribute("data-show-masks", "true");
    await expect(info(page)).toHaveText("Click on a mask to select it.");
  });

  test("SEL-13 a click inside the hole of a mask still selects it", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.m3Hole);
    await expect(info(page)).toContainText("Mask 3 selected");
  });

  test("KEY-05 right click and drag do nothing", async ({ appPage: page }) => {
    const box = (await canvas(page).boundingBox())!;
    await page.mouse.click(box.x + box.width * 0.6, box.y + box.height * 0.7, { button: "right" });
    await expect(info(page)).toHaveText("Click on a mask to select it.");
    await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.7);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * 0.2, box.y + box.height * 0.2, { steps: 5 });
    await page.mouse.up();
    await expect(info(page)).toHaveText("Click on a mask to select it.");
    await expect(canvas(page)).toHaveAttribute("data-show-masks", "true");
  });
});
