import { POINTS, canvas, clickDisplay, expect, info, loadFirst, test, idField } from "./support";

test.describe("keyboard", () => {
  test.beforeEach(async ({ appPage: page }) => {
    await loadFirst(page);
  });

  test("KEY-02 typing d in the id field does not cycle", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.overlap);
    await expect(info(page)).toContainText("Mask 0 selected");
    await idField(page).pressSequentially("d5");
    await expect(info(page)).toContainText("Mask 0 selected");
    await expect(idField(page)).toHaveValue("5");
  });

  test("KEY-02 typing m in the true chs field does not queue a mask", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.overlap);
    await page.getByLabel("True CHs").pressSequentially("m");
    await expect(page.getByTestId("merge-list").getByRole("listitem")).toHaveCount(0);
  });

  test("KEY-03 space on a focused button does not redraw", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.m2);
    await expect(canvas(page)).toHaveAttribute("data-show-masks", "false");
    await page.getByRole("button", { name: "Select for Merge" }).focus();
    await page.keyboard.press("Space");
    await expect(canvas(page)).toHaveAttribute("data-show-masks", "false");
  });

  test("KEY-01 uppercase letters work", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.overlap);
    await page.keyboard.press("Shift+D");
    await expect(info(page)).toContainText("Mask 1 selected");
  });

  test("KEY-01 ctrl combos are ignored", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.overlap);
    await page.keyboard.press("Control+d");
    await expect(info(page)).toContainText("Mask 0 selected");
  });
});
