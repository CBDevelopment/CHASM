import { describe, expect, it } from "vitest";
import {
  candidatesAt,
  clientToDisplay,
  displayToFull,
  identityView,
  pointInPolygon,
  viewToDisplay,
  zoomAt,
} from "./hit-test";
import type { MaskPayload, Polygon } from "./types";

const square = (x: number, y: number, s: number): Polygon => [
  [x, y],
  [x + s, y],
  [x + s, y + s],
  [x, y + s],
];

const mask = (id: string, ...polygons: Polygon[]): MaskPayload => ({
  id,
  area: 1,
  predicted_iou: null,
  derived: false,
  bbox: [0, 0, 1, 1],
  polygons,
});

describe("pointInPolygon", () => {
  it("SEL-02 inside and outside a square", () => {
    const p = square(10, 10, 20);
    expect(pointInPolygon([20, 20], p)).toBe(true);
    expect(pointInPolygon([5, 5], p)).toBe(false);
    expect(pointInPolygon([33, 20], p)).toBe(false);
  });

  it("SEL-02 point on edge counts (1px tolerance)", () => {
    const p = square(10, 10, 20);
    expect(pointInPolygon([10, 20], p)).toBe(true);
    expect(pointInPolygon([30.5, 20], p)).toBe(true);
    expect(pointInPolygon([32, 20], p)).toBe(false);
  });

  it("concave polygon notch is outside", () => {
    const u: Polygon = [
      [0, 0],
      [30, 0],
      [30, 30],
      [20, 30],
      [20, 10],
      [10, 10],
      [10, 30],
      [0, 30],
    ];
    expect(pointInPolygon([5, 20], u)).toBe(true);
    expect(pointInPolygon([15, 20], u)).toBe(false);
  });

  it("degenerate polygons never hit", () => {
    expect(pointInPolygon([1, 1], [])).toBe(false);
    expect(pointInPolygon([1, 1], [[1, 1]])).toBe(false);
  });
});

describe("candidatesAt", () => {
  const big = mask("m0", square(0, 0, 100));
  const mid = mask("m1", square(20, 20, 40));
  const small = mask("m2", square(30, 30, 10));
  const far = mask("m3", square(200, 200, 10));

  it("SEL-02 returns candidates bottom first (array order)", () => {
    expect(candidatesAt([big, mid, small, far], [35, 35])).toEqual(["m0", "m1", "m2"]);
    expect(candidatesAt([big, mid, small, far], [25, 25])).toEqual(["m0", "m1"]);
    expect(candidatesAt([big, mid, small, far], [90, 90])).toEqual(["m0"]);
  });

  it("SEL-06 empty area yields no candidates", () => {
    expect(candidatesAt([big, mid], [500, 500])).toEqual([]);
  });

  it("SEL-12 one mask with two components yields one candidate", () => {
    const two = mask("m9", square(0, 0, 10), square(5, 5, 10));
    expect(candidatesAt([two], [7, 7])).toEqual(["m9"]);
  });

  it("SEL-13 point in hole hits mask (holes are filled)", () => {
    // Only the external contour is sent, so a hole is just interior.
    const ring = mask("m4", square(0, 0, 100));
    expect(candidatesAt([ring], [50, 50])).toEqual(["m4"]);
  });

  it("SEL-02 interior counts regardless of visibility (pure geometry)", () => {
    expect(candidatesAt([big], [50, 50])).toEqual(["m0"]);
  });
});

describe("coordinate mapping", () => {
  it("SCR-04 maps client coords to display px under css scaling", () => {
    const rect = { left: 100, top: 50, width: 400, height: 300 };
    expect(clientToDisplay([300, 200], rect, { width: 800, height: 600 })).toEqual([400, 300]);
    expect(clientToDisplay([100, 50], rect, { width: 800, height: 600 })).toEqual([0, 0]);
  });

  it("RND-04 display to full res roundtrip", () => {
    expect(displayToFull([100, 50], 3.3)).toEqual([330, 165]);
    const [x, y] = displayToFull([12.5, 40], 2);
    expect([x / 2, y / 2]).toEqual([12.5, 40]);
  });

  it("ERR-05 display scale polygons: scale is carried per drawing", () => {
    const a = displayToFull([10, 10], 2.5);
    const b = displayToFull([10, 10], 4);
    expect(a).not.toEqual(b);
  });

  it("IMP-07 transform inverse under zoom", () => {
    const v = zoomAt(identityView(), 2, [100, 100]);
    // The point under the cursor stays under the cursor.
    expect(viewToDisplay(v, [100, 100])).toEqual([100, 100]);
    // A screen point right of the cursor maps to half the distance in display space.
    const [x, y] = viewToDisplay(v, [200, 100]);
    expect(x).toBeCloseTo(150);
    expect(y).toBeCloseTo(100);
  });

  it("IMP-07 zoom is clamped and reset-able", () => {
    expect(zoomAt(identityView(), 100, [0, 0]).zoom).toBeLessThanOrEqual(8);
    expect(zoomAt(identityView(), 0.01, [0, 0]).zoom).toBe(1);
  });
});
