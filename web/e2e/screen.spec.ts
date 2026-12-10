import { expect, loadFirst, canvas, test, idField } from "./support";

test.describe("screen and widgets", () => {
  test("SCR-01 page title is Synoptic Map Viewer", async ({ appPage: page }) => {
    await expect(page).toHaveTitle("Synoptic Map Viewer");
    await expect(page.getByRole("heading", { level: 1 })).toHaveText("Synoptic Map Viewer");
  });

  test("SCR-03 two column layout, all widgets visible", async ({ appPage: page }) => {
    await loadFirst(page);
    const left = await canvas(page).boundingBox();
    const right = await page.getByRole("complementary", { name: "Controls" }).boundingBox();
    expect(left && right && right.x > left.x + left.width - 1).toBeTruthy();
    for (const name of [
      "Previous Drawing", "Next Drawing", "Save Coronal Hole",
      "Select for Merge", "Merge Selected Masks", "Subtract Selected Masks",
    ]) {
      await expect(page.getByRole("button", { name })).toBeVisible();
    }
    for (const label of ["No Coronal Holes", "True CHs", "Saved CHs", "ID", "Confidence", "Polarity", "Flag Bad"]) {
      const exact = label !== "Confidence" && label !== "Polarity"; // select labels include their options
      await expect(page.getByLabel(label, { exact })).toBeVisible();
    }
  });

  test("SCR-04 canvas matches image aspect", async ({ appPage: page }) => {
    await loadFirst(page);
    const box = (await canvas(page).boundingBox())!;
    expect(box.width / box.height).toBeCloseTo(200 / 150, 1);
  });

  test("SCR-05 merge panel visible", async ({ appPage: page }) => {
    await loadFirst(page);
    await expect(page.getByTestId("merge-panel")).toBeVisible();
  });

  test("SCR-08 controls panel title", async ({ appPage: page }) => {
    await expect(page.getByRole("heading", { name: "Coronal Hole Masks" })).toBeVisible();
  });

  test("SCR-21 controls order: counts, then id/confidence/polarity, then flag, then save", async ({ appPage: page }) => {
    await loadFirst(page);
    const y = async (loc: ReturnType<typeof page.getByLabel>) => (await loc.boundingBox())!.y;
    const trueChs = await y(page.getByLabel("True CHs"));
    const id = await y(idField(page));
    const flag = await y(page.getByLabel("Flag Bad"));
    const save = (await page.getByRole("button", { name: "Save Coronal Hole" }).boundingBox())!.y;
    expect(trueChs).toBeLessThan(id);
    expect(id).toBeLessThan(flag);
    expect(flag).toBeLessThan(save);
  });
});
