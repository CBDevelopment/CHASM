import { describe, expect, it } from "vitest";
import { CORE_KEYS, keyAction, type KeyInfo } from "./keys";

const k = (key: string, over: Partial<KeyInfo> = {}): KeyInfo => ({
  key,
  ctrlKey: false,
  metaKey: false,
  altKey: false,
  target: { tag: "body", type: null, editable: false, role: null },
  ...over,
});
const inTag = (tag: string, type: string | null = null): KeyInfo["target"] => ({
  tag,
  type,
  editable: false,
  role: null,
});

describe("keyAction", () => {
  it("KEY-04 mapping table is exactly d m s space", () => {
    expect(Object.keys(CORE_KEYS).sort()).toEqual([" ", "d", "m", "s"].sort());
    expect(keyAction(k("d"))).toBe("cycle");
    expect(keyAction(k("m"))).toBe("mergeSelect");
    expect(keyAction(k("s"))).toBe("subtract");
    expect(keyAction(k(" "))).toBe("redraw");
    expect(keyAction(k("x"))).toBeNull();
  });

  it("KEY-01 uppercase accepted", () => {
    expect(keyAction(k("D"))).toBe("cycle");
    expect(keyAction(k("M"))).toBe("mergeSelect");
    expect(keyAction(k("S"))).toBe("subtract");
  });

  it("KEY-01 ctrl combos ignored", () => {
    expect(keyAction(k("s", { ctrlKey: true }))).toBeNull();
    expect(keyAction(k("d", { metaKey: true }))).toBeNull();
    expect(keyAction(k("m", { altKey: true }))).toBeNull();
  });

  it("KEY-02 ignored in inputs", () => {
    expect(keyAction(k("d", { target: inTag("input", "text") }))).toBeNull();
    expect(keyAction(k("m", { target: inTag("input", "number") }))).toBeNull();
    expect(keyAction(k(" ", { target: inTag("input", "text") }))).toBeNull();
    expect(keyAction(k("s", { target: inTag("textarea") }))).toBeNull();
    expect(keyAction(k("d", { target: inTag("select") }))).toBeNull();
    expect(
      keyAction(k("d", { target: { tag: "div", type: null, editable: true, role: null } })),
    ).toBeNull();
  });

  it("KEY-03 space on a focused button or checkbox does not redraw", () => {
    expect(keyAction(k(" ", { target: inTag("button") }))).toBeNull();
    expect(keyAction(k(" ", { target: inTag("input", "checkbox") }))).toBeNull();
    expect(
      keyAction(k(" ", { target: { tag: "div", type: null, editable: false, role: "button" } })),
    ).toBeNull();
  });

  it("KEY-03 letters still work on a focused button or checkbox", () => {
    expect(keyAction(k("d", { target: inTag("button") }))).toBe("cycle");
    expect(keyAction(k("m", { target: inTag("input", "checkbox") }))).toBe("mergeSelect");
  });

  it("IMP-10 nav shortcuts", () => {
    expect(keyAction(k("n"))).toBe("next");
    expect(keyAction(k("p"))).toBe("previous");
    expect(keyAction(k("Enter"))).toBe("save");
    expect(keyAction(k("Enter", { target: inTag("button") }))).toBeNull();
    expect(keyAction(k("n", { target: inTag("input", "text") }))).toBeNull();
  });
});
