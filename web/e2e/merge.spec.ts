import { POINTS, clickDisplay, expect, info, loadFirst, test } from "./support";

test.describe("merge and subtract", () => {
  test.beforeEach(async ({ appPage: page }) => {
    await loadFirst(page);
  });

  const queue = async (page: import("@playwright/test").Page, ...pts: (readonly [number, number])[]) => {
    for (const p of pts) {
      await clickDisplay(page, ...p);
      await page.keyboard.press("m");
    }
  };

  test("SCR-06/MRG-01 M queues masks; rows show id, order and a thumbnail", async ({ appPage: page }) => {
    await queue(page, POINTS.m0Only, POINTS.m1Only);
    const rows = page.getByTestId("merge-list").getByRole("listitem");
    await expect(rows).toHaveCount(2);
    await expect(rows.nth(0)).toContainText("1. Mask 0 selected to merge.");
    await expect(rows.nth(1)).toContainText("2. Mask 1 selected to merge.");
    await expect(rows.nth(0).getByTestId("thumb")).toBeVisible();
    await expect(page.getByTestId("subtract-hint")).toHaveText("Subtract: Mask 0 minus Mask 1");
  });

  test("SCR-07 the Select for Merge button does the same as M", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.m2);
    await page.getByRole("button", { name: "Select for Merge" }).click();
    await expect(page.getByTestId("merge-list").getByRole("listitem")).toHaveCount(1);
  });

  test("MRG-03 remove a queued row", async ({ appPage: page }) => {
    await queue(page, POINTS.m0Only, POINTS.m1Only);
    await page.getByRole("button", { name: "Remove Mask 0 selected to merge." }).click();
    await expect(page.getByTestId("merge-list").getByRole("listitem")).toHaveCount(1);
  });

  test("MRG-04/06/07 merge draws on top and clears rows", async ({ appPage: page }) => {
    await queue(page, POINTS.m0Only, POINTS.m1Only);
    await page.getByRole("button", { name: "Merge Selected Masks" }).click();
    await expect(page.getByTestId("merge-list").getByRole("listitem")).toHaveCount(0);
    await expect(page.getByTestId("canvas")).toHaveAttribute("data-show-masks", "true");
    await clickDisplay(page, ...POINTS.overlap);
    await expect(info(page)).toHaveText(/Mask d\d+ selected: Area=3600/); // 2000 + 2000 - 400
  });

  test("MRG-05 S subtracts the second from the first", async ({ appPage: page }) => {
    await queue(page, POINTS.m0Only, POINTS.m1Only);
    await page.keyboard.press("s");
    await expect(page.getByTestId("merge-list").getByRole("listitem")).toHaveCount(0);
    await clickDisplay(page, ...POINTS.m0Only);
    await expect(info(page)).toHaveText(/Mask d\d+ selected: Area=1600/); // 2000 - 400
  });

  test("MRG-08 merge with one mask shows message", async ({ appPage: page }) => {
    await queue(page, POINTS.m0Only);
    await page.getByRole("button", { name: "Merge Selected Masks" }).click();
    await expect(page.getByTestId("toast")).toHaveText("Need at least two masks to merge.");
  });

  test("MRG-08 subtract with three shows message", async ({ appPage: page }) => {
    await queue(page, POINTS.m0Only, POINTS.m1Only, POINTS.m2);
    await page.keyboard.press("s");
    await expect(page.getByTestId("toast")).toHaveText("Can only subtract two masks.");
    await expect(page.getByTestId("merge-list").getByRole("listitem")).toHaveCount(3);
  });

  test("MRG-02 queue survives space", async ({ appPage: page }) => {
    await queue(page, POINTS.m0Only);
    await page.keyboard.press("Space");
    await expect(page.getByTestId("merge-list").getByRole("listitem")).toHaveCount(1);
  });
});
