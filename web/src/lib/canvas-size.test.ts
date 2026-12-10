import { describe, expect, it } from "vitest";
import { backingSize } from "./canvas-size";

describe("backingSize", () => {
  it("PERF-04 matches the displayed size at dpr 1 (not the image size)", () => {
    expect(backingSize({ w: 730, h: 557 }, 1, { w: 1600, h: 1220 })).toEqual({ w: 730, h: 557 });
  });

  it("PERF-04 scales with devicePixelRatio", () => {
    expect(backingSize({ w: 730, h: 557 }, 2, { w: 1600, h: 1220 })).toEqual({ w: 1460, h: 1114 });
    expect(backingSize({ w: 730, h: 557 }, 1.25, { w: 1600, h: 1220 }).w).toBe(913);
  });

  it("PERF-04 is not limited by the image size (vector layers stay crisp)", () => {
    expect(backingSize({ w: 700, h: 525 }, 2, { w: 200, h: 150 })).toEqual({ w: 1400, h: 1050 });
  });

  it("PERF-04 keeps the CSS aspect ratio", () => {
    const b = backingSize({ w: 733, h: 559 }, 1.5, { w: 1600, h: 1220 });
    expect(b.w / b.h).toBeCloseTo(733 / 559, 2);
  });

  it("PERF-04 caps the pixel count", () => {
    const b = backingSize({ w: 4000, h: 3000 }, 3, { w: 9000, h: 6750 }, 2_000_000);
    expect(b.w * b.h).toBeLessThanOrEqual(2_000_000);
    expect(b.w / b.h).toBeCloseTo(4 / 3, 1);
  });

  it("degenerate sizes still give a drawable canvas", () => {
    expect(backingSize({ w: 0, h: 0 }, 2, { w: 100, h: 100 })).toEqual({ w: 1, h: 1 });
  });
});
