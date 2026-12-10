import { POINTS, clickDisplay, expect, loadFirst, saveHole, test, idField } from "./support";

test.describe("annotate", () => {
  test.beforeEach(async ({ appPage: page }) => {
    await loadFirst(page);
  });

  test("ANN-01 save button adds a row with the exact label", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.m2);
    await saveHole(page, { id: "5", trueChs: "1" });
    const list = page.getByTestId("saved-list");
    await expect(list.getByRole("listitem")).toHaveCount(1);
    await expect(list).toContainText("ID: 5, Polarity: +, Confidence: 3, Flagged Bad: False");
    await expect(page.getByTestId("saved-count")).toHaveValue("1");
  });

  test("ANN-02 save without selection is blocked with message", async ({ appPage: page }) => {
    await page.getByRole("button", { name: "Save Coronal Hole" }).click();
    await expect(page.getByTestId("toast")).toHaveText("No mask selected");
    await expect(page.getByTestId("saved-count")).toHaveValue("0");
  });

  test("SCR-11 letters rejected in true chs and id", async ({ appPage: page }) => {
    const t = page.getByLabel("True CHs");
    await t.pressSequentially("1a2");
    await expect(t).toHaveValue("12");
    const id = idField(page);
    await id.pressSequentially("x9");
    await expect(id).toHaveValue("9");
  });

  test("SCR-15/16 confidence and polarity are saved", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.m2);
    await page.getByLabel("Confidence").selectOption("4");
    await page.getByLabel("Polarity").selectOption("-");
    await saveHole(page, { id: "8", trueChs: "1" });
    await expect(page.getByTestId("saved-list")).toContainText("ID: 8, Polarity: -, Confidence: 4");
  });

  test("SCR-17 flag bad toggles and persists after save", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.m2);
    await page.getByLabel("Flag Bad").check();
    await saveHole(page, { id: "3", trueChs: "1" });
    await expect(page.getByTestId("saved-list")).toContainText("Flagged Bad: True");
    await expect(page.getByLabel("Flag Bad")).toBeChecked();
  });

  test("SEL-15 selection survives save", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.m2);
    await saveHole(page, { id: "3", trueChs: "1" });
    await expect(page.getByTestId("info")).toContainText("Mask 2 selected");
  });

  test("ANN-06 delete row updates saved count", async ({ appPage: page }) => {
    await clickDisplay(page, ...POINTS.m2);
    await saveHole(page, { id: "3", trueChs: "1" });
    await page.getByRole("button", { name: "Delete saved coronal hole 1" }).click();
    await expect(page.getByTestId("saved-count")).toHaveValue("0");
    await expect(page.getByTestId("saved-list").getByRole("listitem")).toHaveCount(0);
  });

  test("SCR-10 no-CH sets true chs to 0", async ({ appPage: page }) => {
    await page.getByLabel("No Coronal Holes").check();
    await expect(page.getByLabel("True CHs")).toHaveValue("0");
  });
});
