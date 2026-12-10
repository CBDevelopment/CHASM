import { describe, expect, it } from "vitest";
import { colorForIndex, maskColor, SELECTION_OUTLINE } from "./colors";

describe("colorForIndex", () => {
  it("SEL-10 stable per index (Space does not reshuffle)", () => {
    expect(colorForIndex(3)).toBe(colorForIndex(3));
    expect(colorForIndex(3)).not.toBe(colorForIndex(4));
  });

  it("RND-01 produces #rrggbb", () => {
    for (let i = 0; i < 50; i++) expect(colorForIndex(i)).toMatch(/^#[0-9a-f]{6}$/);
  });

  it("derived mask ids get stable colours too", () => {
    expect(maskColor("d1")).toBe(maskColor("d1"));
    expect(maskColor("m5")).toBe(colorForIndex(5));
    expect(maskColor("d1")).not.toBe(maskColor("d2"));
  });
});

describe("selected outline", () => {
  it("IMP-05/CLS-26 is one plain red 2px line: no halo, no colour dependence", () => {
    expect(SELECTION_OUTLINE).toEqual({ color: "#ff0000", width: 2 });
  });
});
