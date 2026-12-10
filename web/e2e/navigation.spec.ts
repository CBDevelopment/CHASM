import { DRAWING_NAMES, canvas, expect, loadFirst, nextButton, previousButton, saveHole, clickDisplay, POINTS, test } from "./support";

test.describe("navigation", () => {
  test("SCR-02 starts blank until first Next", async ({ appPage: page }) => {
    await expect(page.getByTestId("canvas-empty")).toBeVisible();
    await expect(canvas(page)).toHaveCount(0);
    await expect(page.getByTestId("progress")).toHaveText("0 of 3");
  });

  test("NAV-01 first Next loads the first unannotated drawing", async ({ appPage: page }) => {
    await loadFirst(page);
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[0]!);
    await expect(page.getByTestId("progress")).toHaveText("1 of 3");
  });

  test("NAV-04 next and previous buttons; annotated drawings are skipped going forward", async ({ appPage: page }) => {
    await loadFirst(page);
    await page.getByLabel("No Coronal Holes").check();
    await nextButton(page).click();
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[2]!);
    await expect(page.getByTestId("progress")).toHaveText("3 of 3");
  });

  test("NAV-06 done state at end", async ({ appPage: page }) => {
    await loadFirst(page);
    await page.getByLabel("No Coronal Holes").check();
    await nextButton(page).click();
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[2]!);
    await page.getByLabel("No Coronal Holes").check();
    await nextButton(page).click();
    await expect(page.getByTestId("done")).toBeVisible();
  });

  test("NAV-07/08 previous goes back (not skipping annotated) and shows the saved annotation", async ({ appPage: page }) => {
    await loadFirst(page);
    await page.getByLabel("No Coronal Holes").check();
    await nextButton(page).click();
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[2]!);
    await previousButton(page).click();
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[1]!);
    await expect(page.getByTestId("saved-list")).toContainText("ID: 87, Polarity: -, Confidence: 3, Flagged Bad: False");
    await expect(page.getByLabel("True CHs")).toHaveValue("1");
    await expect(page.getByTestId("saved-count")).toHaveValue("1");
    await expect(page.getByTestId("save-state")).toHaveText("Saved"); // loaded an existing annotation
  });

  test("NAV-07 previous saves the current drawing first", async ({ appPage: page, app }) => {
    await loadFirst(page);
    await page.getByLabel("No Coronal Holes").check();
    await nextButton(page).click(); // drawing 2
    await clickDisplay(page, ...POINTS.m2);
    await saveHole(page, { id: "7", trueChs: "1" });
    await previousButton(page).click();
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[1]!);
    const { existsSync } = await import("node:fs");
    expect(existsSync(app.saved("2024", "DATA-boul_neutl_fd_20240101_0945.npz"))).toBe(true);
  });

  test("NAV-02 next saves and clears the list", async ({ appPage: page }) => {
    await loadFirst(page);
    await clickDisplay(page, ...POINTS.m0Only);
    await saveHole(page, { id: "12", trueChs: "1" });
    await expect(page.getByTestId("saved-count")).toHaveValue("1");
    await nextButton(page).click();
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[2]!);
    await expect(page.getByTestId("saved-count")).toHaveValue("0");
    await expect(page.getByLabel("True CHs")).toHaveValue("");
  });
});
