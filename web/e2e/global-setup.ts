import { existsSync } from "node:fs";
import { resolve } from "node:path";

// Fail fast, with the fix, if what the suite needs is missing (ERR-09).
export default function globalSetup() {
  const repo = resolve(import.meta.dirname, "..", "..");
  const missing: string[] = [];
  if (!existsSync(resolve(repo, "src", "chasm", "gui", "static", "index.html"))) {
    missing.push("the web bundle: run `npm run build` in web/");
  }
  if (!existsSync(resolve(repo, "tests", "gui_dataset.py"))) {
    missing.push("tests/gui_dataset.py (the fixture dataset builder)");
  }
  if (missing.length) {
    throw new Error(`e2e prerequisites missing:\n - ${missing.join("\n - ")}`);
  }
}
