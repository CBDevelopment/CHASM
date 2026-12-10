import { rmSync } from "node:fs";
import { join } from "node:path";
import { cleanup, expect, nextButton, startApp, test as base, loadFirst, DRAWING_NAMES } from "./support";

const test = base;

test.describe("errors", () => {
  test("ERR-02 server down shows toast", async ({ appPage: page, app }) => {
    await loadFirst(page);
    await page.getByLabel("No Coronal Holes").check();
    await app.stop();
    await nextButton(page).click();
    await expect(page.getByTestId("toast")).toContainText("Cannot reach the CHASM server");
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[0]!);
  });

  test("DAT-13 missing mask file shows an error and Next continues", async ({ page }) => {
    const app = await startApp((d) => rmSync(join(d.sam_masks, "2017", "2017-01-01T03-30_SAMMask.npz")));
    try {
      await page.goto(`${app.url}?ui=modern`);
      await nextButton(page).click();
      await expect(page.getByTestId("toast")).toBeVisible();
      await expect(page.getByTestId("canvas")).toBeVisible();
      // drawing 0 was unopenable, drawing 1 is annotated: it lands on the third.
      await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[2]!);
    } finally {
      await app.stop();
      cleanup(app);
    }
  });
});
