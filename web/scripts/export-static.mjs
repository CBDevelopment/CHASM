// Copies the Next.js static export (web/out) into the Python package so
// `chasm gui` can serve it. Only touches src/chasm/gui/static.
import { cpSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const out = resolve(root, "out");
const dest = resolve(root, "..", "src", "chasm", "gui", "static");

if (!existsSync(resolve(out, "index.html"))) {
  console.error(`No export found at ${out}. Run "next build" first.`);
  process.exit(1);
}
rmSync(dest, { recursive: true, force: true });
mkdirSync(dest, { recursive: true });
cpSync(out, dest, { recursive: true });
console.log(`Copied ${out} -> ${dest}`);
