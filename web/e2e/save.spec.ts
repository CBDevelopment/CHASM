import { existsSync } from "node:fs";
import {
  DRAWING_NAMES, POINTS, clickDisplay, expect, loadFirst, nextButton, readJson, saveHole, test,
} from "./support";

const STEM = "boul_neutl_fd_20170101_0330";

test.describe("saving", () => {
  test("SAV-07/12 next writes the published npz and a json copy", async ({ appPage: page, app }) => {
    await loadFirst(page);
    await clickDisplay(page, ...POINTS.m0Only);
    await saveHole(page, { id: "12", trueChs: "1" });
    await nextButton(page).click();
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[2]!);
    expect(existsSync(app.saved("2017", `DATA-${STEM}.npz`))).toBe(true);
    const json = readJson(app.saved("2017", `DATA-${STEM}.json`)) as Record<string, unknown>;
    expect(typeof json.elapsed_seconds).toBe("number");
    expect(JSON.stringify(json)).toContain("12");
  });

  test("SAV-03 next with nothing prompts; skip writes nothing", async ({ appPage: page, app }) => {
    await loadFirst(page);
    await nextButton(page).click();
    const dialog = page.getByRole("dialog");
    await expect(dialog).toBeVisible();
    await dialog.getByRole("button", { name: "Skip without saving" }).click();
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[2]!);
    expect(existsSync(app.saved("2017", `DATA-${STEM}.npz`))).toBe(false);
  });

  test("SAV-03 prompt: mark no coronal holes saves an empty selection", async ({ appPage: page, app }) => {
    await loadFirst(page);
    await nextButton(page).click();
    await page.getByRole("button", { name: "Mark no coronal holes" }).click();
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[2]!);
    expect(existsSync(app.saved("2017", `DATA-${STEM}.npz`))).toBe(true);
  });

  test("SAV-05 annotations without true CHs block Next with a message", async ({ appPage: page }) => {
    await loadFirst(page);
    await clickDisplay(page, ...POINTS.m0Only);
    await saveHole(page, { id: "1" });
    await nextButton(page).click();
    await expect(page.getByTestId("toast")).toContainText("true number of coronal holes");
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[0]!);
  });

  test("NAV-05 restart resumes at the first undone drawing", async ({ appPage: page, app }) => {
    await loadFirst(page);
    await page.getByLabel("No Coronal Holes").check();
    await nextButton(page).click();
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[2]!);
    await app.restart();
    await page.goto(`${app.url}?ui=modern`);
    await loadFirst(page);
    await expect(page.getByTestId("filename")).toHaveText(DRAWING_NAMES[2]!);
  });

  test("KEY-07 beforeunload prompt when unsaved", async ({ appPage: page }) => {
    await loadFirst(page);
    await clickDisplay(page, ...POINTS.m0Only);
    await saveHole(page, { id: "1", trueChs: "1" });
    await expect(page.getByTestId("save-dot")).toHaveAttribute("aria-label", "unsaved changes");
    const dialog = page.waitForEvent("dialog");
    await page.close({ runBeforeUnload: true });
    const d = await dialog;
    expect(d.type()).toBe("beforeunload");
    await d.dismiss();
  });

  test("KEY-07 no prompt when clean", async ({ appPage: page }) => {
    await loadFirst(page);
    let prompted = false;
    page.on("dialog", (d) => {
      prompted = true;
      void d.dismiss();
    });
    await page.close({ runBeforeUnload: true });
    expect(prompted).toBe(false);
    await expect.poll(() => page.isClosed()).toBe(true);
  });
});
