import { describe, expect, it } from "vitest";
import { thumbnailPolygon } from "./thumbnail";
import type { MaskPayload, Polygon } from "./types";

const sq = (x: number, y: number, w: number, h: number): Polygon => [
  [x, y],
  [x + w, y],
  [x + w, y + h],
  [x, y + h],
];
const mask = (...polygons: Polygon[]): MaskPayload => ({
  id: "m0",
  area: 1,
  predicted_iou: null,
  derived: false,
  bbox: [0, 0, 1, 1],
  polygons,
});

describe("thumbnailPolygon", () => {
  it("THM-01 fits box centred", () => {
    const pts = thumbnailPolygon(mask(sq(100, 100, 40, 20)), 50);
    const xs = pts.map((p) => p[0]);
    const ys = pts.map((p) => p[1]);
    expect(Math.max(...xs) - Math.min(...xs)).toBeLessThanOrEqual(50);
    expect(Math.max(...ys) - Math.min(...ys)).toBeLessThanOrEqual(50);
    // Wide shape: touches left/right, centred vertically.
    expect(Math.min(...xs)).toBe(0);
    expect(Math.max(...xs)).toBe(50);
    expect(Math.abs((Math.min(...ys) + Math.max(...ys)) / 2 - 25)).toBeLessThanOrEqual(1);
  });

  it("THM-01 uniform scale (aspect ratio kept)", () => {
    const pts = thumbnailPolygon(mask(sq(0, 0, 40, 20)), 80);
    const w = Math.max(...pts.map((p) => p[0])) - Math.min(...pts.map((p) => p[0]));
    const h = Math.max(...pts.map((p) => p[1])) - Math.min(...pts.map((p) => p[1]));
    expect(w / h).toBeCloseTo(2, 1);
  });

  it("THM-01 uses the largest external contour only", () => {
    const pts = thumbnailPolygon(mask(sq(0, 0, 5, 5), sq(100, 100, 50, 50)), 50);
    expect(pts.length).toBe(4);
    expect(Math.max(...pts.map((p) => p[0]))).toBe(50);
  });

  it("THM-01 coordinates are integer-truncated", () => {
    const pts = thumbnailPolygon(mask(sq(0, 0, 33, 17)), 75);
    for (const [x, y] of pts) {
      expect(Number.isInteger(x)).toBe(true);
      expect(Number.isInteger(y)).toBe(true);
    }
  });

  it("CLS-14 fits a rectangular box (the classic 70x50 thumbnail)", () => {
    const pts = thumbnailPolygon(mask(sq(0, 0, 40, 40)), { w: 70, h: 50 });
    const xs = pts.map((p) => p[0]);
    const ys = pts.map((p) => p[1]);
    expect(Math.max(...ys) - Math.min(...ys)).toBe(50); // height limits a square shape
    expect(Math.max(...xs) - Math.min(...xs)).toBe(50);
    expect(Math.min(...xs)).toBe(10); // centred horizontally in 70
  });

  it("THM-02 empty polygon draws nothing", () => {
    expect(thumbnailPolygon(mask(), 50)).toEqual([]);
    expect(thumbnailPolygon(mask([] as Polygon), 50)).toEqual([]);
  });

  it("degenerate zero-size polygon draws nothing", () => {
    expect(thumbnailPolygon(mask([[5, 5], [5, 5], [5, 5]]), 50)).toEqual([]);
  });
});
