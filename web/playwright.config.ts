import { defineConfig, devices } from "@playwright/test";

// Every test starts its own `chasm gui` on a free port with a fresh synthetic dataset
// (see e2e/support.ts), so tests can write to disk without affecting each other.
export default defineConfig<{ uiMode: "modern" | "classic" }>({
  testDir: "./e2e",
  testMatch: "**/*.spec.ts",
  globalSetup: "./e2e/global-setup.ts",
  timeout: 45_000,
  expect: { timeout: 7_000 },
  fullyParallel: true,
  workers: process.env.CI ? 2 : 3,
  retries: 0,
  reporter: [["list"]],
  use: {
    ...devices["Desktop Chrome"],
    viewport: { width: 1400, height: 900 },
    trace: "retain-on-failure",
  },
  projects: [
    {
      // Classic is the default UI: the behaviour specs run against it first, plus its own, pointer and perf specs.
      name: "classic",
      testMatch: /(selection|merge|annotate|keys|classic|pointer|perf)\.spec\.ts/,
      use: { uiMode: "classic" },
    },
    {
      // The Modern layout (?ui=modern): every spec except the classic-only ones.
      name: "modern",
      testIgnore: /(classic|pointer|perf)\.spec\.ts/,
      use: { uiMode: "modern" },
    },
  ],
});
