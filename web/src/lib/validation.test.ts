import { describe, expect, it } from "vitest";
import {
  digitsOnly,
  mergeProblem,
  planLeave,
  subtractProblem,
  validateAnnotation,
} from "./validation";
import type { SavedAnnotation } from "./types";

const ann = (maskId: string, id = "1"): SavedAnnotation => ({
  mask: { id: maskId, area: 1, predicted_iou: null, derived: false, bbox: [0, 0, 1, 1], polygons: [] },
  confidence: "3",
  id,
  polarity: "+",
  flagged: false,
});

describe("digitsOnly", () => {
  it("SCR-11 true chs digits only", () => {
    expect(digitsOnly("")).toBe(true);
    expect(digitsOnly("12")).toBe(true);
    expect(digitsOnly("1a")).toBe(false);
    expect(digitsOnly("-1")).toBe(false);
    expect(digitsOnly("1.5")).toBe(false);
  });

  it("SCR-14 id digits only", () => {
    expect(digitsOnly("87")).toBe(true);
    expect(digitsOnly("8 7")).toBe(false);
  });
});

describe("validateAnnotation warnings", () => {
  it("SCR-14 duplicate id warns", () => {
    const w = validateAnnotation([ann("m0", "5")], { maskId: "m1", id: "5" });
    expect(w.join(" ")).toMatch(/id 5/i);
  });

  it("ANN-05 duplicate mask warns", () => {
    expect(validateAnnotation([ann("m0")], { maskId: "m0", id: "2" }).join(" ")).toMatch(/already/i);
  });

  it("ANN-05 empty id warns", () => {
    expect(validateAnnotation([], { maskId: "m0", id: "" }).join(" ")).toMatch(/empty|no id/i);
  });

  it("SAV-17 warnings do not block save (returns strings only, never throws)", () => {
    expect(Array.isArray(validateAnnotation([ann("m0", "1")], { maskId: "m0", id: "1" }))).toBe(true);
  });

  it("clean annotation has no warnings", () => {
    expect(validateAnnotation([], { maskId: "m0", id: "4" })).toEqual([]);
  });
});

describe("planLeave (Next/Previous save rules)", () => {
  it("SAV-02 save when at least one annotation and true chs given", () => {
    expect(planLeave({ annotations: 2, noCh: false, trueChs: "2" }, "next")).toEqual({ kind: "save" });
  });

  it("SAV-05 true chs required with annotations", () => {
    const p = planLeave({ annotations: 1, noCh: false, trueChs: "" }, "next");
    expect(p.kind).toBe("invalid");
  });

  it("true chs may be 0", () => {
    expect(planLeave({ annotations: 0, noCh: true, trueChs: "0" }, "next")).toEqual({ kind: "save" });
  });

  it("SAV-03 next with nothing prompts", () => {
    expect(planLeave({ annotations: 0, noCh: false, trueChs: "" }, "next")).toEqual({ kind: "confirmSkip" });
  });

  it("previous with nothing goes back without prompting", () => {
    expect(planLeave({ annotations: 0, noCh: false, trueChs: "" }, "previous")).toEqual({ kind: "skip" });
  });

  it("no-CH only permits zero annotations", () => {
    const p = planLeave({ annotations: 2, noCh: true, trueChs: "2" }, "next");
    expect(p.kind).toBe("invalid");
  });

  it("no-CH with empty true chs is treated as 0 (still saves)", () => {
    expect(planLeave({ annotations: 0, noCh: true, trueChs: "" }, "next")).toEqual({ kind: "save" });
  });
});

describe("merge / subtract preconditions", () => {
  it("MRG-08 merge needs two", () => {
    expect(mergeProblem(["m1"])).toBe("Need at least two masks to merge.");
    expect(mergeProblem([])).toBe("Need at least two masks to merge.");
    expect(mergeProblem(["m1", "m2"])).toBeNull();
    expect(mergeProblem(["m1", "m2", "m3"])).toBeNull();
  });

  it("MRG-08 subtract needs exactly two", () => {
    expect(subtractProblem(["m1"])).toBe("Can only subtract two masks.");
    expect(subtractProblem(["m1", "m2", "m3"])).toBe("Can only subtract two masks.");
    expect(subtractProblem(["m1", "m2"])).toBeNull();
  });
});
