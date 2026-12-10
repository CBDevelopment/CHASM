import { describe, expect, it } from "vitest";
import {
  createTimer,
  infoText,
  initialState,
  maskLabel,
  progressText,
  queueRows,
  saveStatus,
  saveStatusText,
  reduce,
  savedRowLabel,
  subtractHint,
  toSaveRequest,
  type Action,
  type AppState,
} from "./state";
import type { DrawingPayload, MaskPayload } from "./types";

const mask = (id: string, area = 1000): MaskPayload => ({
  id,
  area,
  predicted_iou: 0.9,
  derived: id.startsWith("d"),
  bbox: [0, 0, 10, 10],
  polygons: [
    [
      [0, 0],
      [10, 0],
      [10, 10],
      [0, 10],
    ],
  ],
});

const drawing = (over: Partial<DrawingPayload> = {}): DrawingPayload => ({
  index: 0,
  name: "boul_neutl_fd_20170101_0330.jpg",
  year: "2017",
  date: "2017-01-01",
  time: "03:30",
  width: 3010,
  height: 2296,
  display_width: 1600,
  display_height: 1220,
  scale: 1.88,
  image_url: "/api/drawings/0/image",
  masks: [mask("m0"), mask("m1", 2500), mask("m2"), mask("m7", 4321)],
  existing: null,
  warnings: [],
  ...over,
});

const run = (s: AppState, ...actions: Action[]): AppState => actions.reduce(reduce, s);
const loaded = (over: Partial<DrawingPayload> = {}, total = 3): AppState =>
  run(initialState(), { type: "loaded", drawing: drawing(over), total });

describe("defaults", () => {
  it("SCR-15 default confidence 3", () => {
    expect(initialState().form.confidence).toBe("3");
  });
  it("SCR-16 default polarity plus", () => {
    expect(initialState().form.polarity).toBe("+");
  });
  it("SCR-02 starts blank", () => {
    const s = initialState();
    expect(s.drawing).toBeNull();
    expect(s.masks).toEqual([]);
  });
  it("SCR-10 / SCR-17 other defaults", () => {
    const f = initialState().form;
    expect(f.noCh).toBe(false);
    expect(f.flagged).toBe(false);
    expect(f.trueChs).toBe("");
    expect(f.id).toBe("");
  });
});

describe("selection", () => {
  it("SEL-01 click hides all masks", () => {
    const s = run(loaded(), { type: "click", ids: ["m0", "m1"] });
    expect(s.showMasks).toBe(false);
  });

  it("SEL-03 click selects bottom-most", () => {
    const s = run(loaded(), { type: "click", ids: ["m0", "m1"] });
    expect(s.selectedId).toBe("m0");
  });

  it("SEL-06 click on empty clears selection", () => {
    const s = run(loaded(), { type: "click", ids: ["m0"] }, { type: "click", ids: [] });
    expect(s.selectedId).toBeNull();
    expect(infoText(s)).toBe("None");
  });

  it("SEL-07 first d goes to second candidate", () => {
    const s = run(loaded(), { type: "click", ids: ["m0", "m1", "m2"] }, { type: "cycle" });
    expect(s.selectedId).toBe("m1");
  });

  it("SEL-07 d cycles bottom to top and wraps", () => {
    const s = run(
      loaded(),
      { type: "click", ids: ["m0", "m1", "m2"] },
      { type: "cycle" },
      { type: "cycle" },
      { type: "cycle" },
    );
    expect(s.selectedId).toBe("m0");
  });

  it("SEL-07 one candidate cycles to itself", () => {
    const s = run(loaded(), { type: "click", ids: ["m0"] }, { type: "cycle" });
    expect(s.selectedId).toBe("m0");
  });

  it("SEL-08 d without click is noop", () => {
    const before = loaded();
    const after = run(before, { type: "cycle" });
    expect(after.selectedId).toBeNull();
    expect(infoText(after)).toBe("Click on a mask to select it.");
  });

  it("SEL-09 d with no candidates shows None", () => {
    const s = run(loaded(), { type: "click", ids: [] }, { type: "cycle" });
    expect(infoText(s)).toBe("None");
    expect(s.selectedId).toBeNull();
  });

  it("SEL-10 space shows all masks again and clears selection", () => {
    const s = run(loaded(), { type: "click", ids: ["m0"] }, { type: "redraw" });
    expect(s.showMasks).toBe(true);
    expect(s.selectedId).toBeNull();
    expect(infoText(s)).toBe("Click on a mask to select it.");
  });

  it("SEL-10 space keeps merge queue", () => {
    const s = run(
      loaded(),
      { type: "click", ids: ["m0"] },
      { type: "mergeSelect" },
      { type: "redraw" },
    );
    expect(s.queue).toEqual(["m0"]);
  });

  it("SEL-11 redraw replaces not appends", () => {
    const before = loaded();
    const s = run(before, { type: "redraw" }, { type: "redraw" });
    expect(s.masks).toHaveLength(before.masks.length);
  });

  it("SEL-05 info text strings", () => {
    expect(infoText(loaded())).toBe("Click on a mask to select it.");
    expect(infoText(run(loaded(), { type: "click", ids: ["m7"] }))).toBe(
      "Mask 7 selected: Area=4321",
    );
  });

  it("SEL-15 selection survives save", () => {
    const s = run(
      loaded(),
      { type: "click", ids: ["m0"] },
      { type: "setForm", patch: { trueChs: "1" } },
      { type: "addAnnotation" },
      { type: "saved" },
    );
    expect(s.selectedId).toBe("m0");
  });

  it("SEL-15 selection cleared on drawing change", () => {
    const s = run(
      loaded(),
      { type: "click", ids: ["m0"] },
      { type: "loaded", drawing: drawing({ index: 1 }), total: 3 },
    );
    expect(s.selectedId).toBeNull();
    expect(s.showMasks).toBe(true);
  });
});

describe("merge queue", () => {
  const selected = (id: string): AppState => run(loaded(), { type: "click", ids: [id] });

  it("MRG-01 m adds current candidate", () => {
    expect(run(selected("m1"), { type: "mergeSelect" }).queue).toEqual(["m1"]);
  });

  it("MRG-01 m without candidates noop", () => {
    expect(run(loaded(), { type: "mergeSelect" }).queue).toEqual([]);
    expect(run(loaded(), { type: "click", ids: [] }, { type: "mergeSelect" }).queue).toEqual([]);
  });

  it("MRG-01 m keeps selection", () => {
    const s = run(selected("m1"), { type: "mergeSelect" });
    expect(s.selectedId).toBe("m1");
  });

  it("MRG-02 queue dedupes by mask", () => {
    const s = run(selected("m1"), { type: "mergeSelect" }, { type: "mergeSelect" });
    expect(s.queue).toEqual(["m1"]);
  });

  it("MRG-02 queue survives space", () => {
    const s = run(selected("m1"), { type: "mergeSelect" }, { type: "redraw" });
    expect(s.queue).toEqual(["m1"]);
  });

  it("MRG-03 remove row", () => {
    const s = run(
      selected("m1"),
      { type: "mergeSelect" },
      { type: "click", ids: ["m2"] },
      { type: "mergeSelect" },
      { type: "removeQueued", id: "m1" },
    );
    expect(s.queue).toEqual(["m2"]);
  });

  it("SCR-06 queue rows carry mask id and order", () => {
    const s = run(
      selected("m1"),
      { type: "mergeSelect" },
      { type: "click", ids: ["m7"] },
      { type: "mergeSelect" },
    );
    expect(queueRows(s)).toEqual([
      { id: "m1", position: 1, label: "Mask 1 selected to merge." },
      { id: "m7", position: 2, label: "Mask 7 selected to merge." },
    ]);
  });

  it("MRG-05 queue shows first minus second", () => {
    expect(subtractHint(["m1", "m7"])).toBe("Mask 1 minus Mask 7");
    expect(subtractHint(["m1"])).toBe("");
    expect(subtractHint(["m1", "m2", "m3"])).toBe("");
  });

  it("MRG-06/07 derived result replaces operands, nothing selected, queue empty", () => {
    const s = run(
      selected("m1"),
      { type: "mergeSelect" },
      { type: "click", ids: ["m2"] },
      { type: "mergeSelect" },
      { type: "derived", mask: mask("d1", 50), removed: ["m1", "m2"] },
    );
    expect(s.masks.map((m) => m.id)).toEqual(["m0", "m7", "d1"]);
    expect(s.queue).toEqual([]);
    expect(s.selectedId).toBeNull();
    expect(s.showMasks).toBe(true);
  });

  it("MRG-11 queue cleared on drawing change", () => {
    const s = run(
      selected("m1"),
      { type: "mergeSelect" },
      { type: "loaded", drawing: drawing({ index: 1 }), total: 3 },
    );
    expect(s.queue).toEqual([]);
  });
});

describe("annotations", () => {
  const ready = (): AppState =>
    run(loaded(), { type: "click", ids: ["m1"] }, { type: "setForm", patch: { id: "87", trueChs: "1" } });

  it("ANN-01 save adds annotation from form and selection", () => {
    const s = run(ready(), { type: "addAnnotation" });
    expect(s.annotations).toHaveLength(1);
    expect(s.annotations[0]).toMatchObject({
      id: "87",
      confidence: "3",
      polarity: "+",
      flagged: false,
    });
    expect(s.annotations[0]?.mask.id).toBe("m1");
    expect(s.dirty).toBe(true);
  });

  it("ANN-02 save without selection is blocked with message", () => {
    const s = run(loaded(), { type: "addAnnotation" });
    expect(s.annotations).toHaveLength(0);
    expect(s.notice?.text).toBe("No mask selected");
    expect(s.notice?.kind).toBe("error");
  });

  it("ANN-05 duplicates are allowed with a warning", () => {
    const s = run(ready(), { type: "addAnnotation" }, { type: "addAnnotation" });
    expect(s.annotations).toHaveLength(2);
    expect(s.notice?.kind).toBe("warn");
  });

  it("SCR-12 saved count tracks list", () => {
    const s = run(ready(), { type: "addAnnotation" }, { type: "addAnnotation" });
    expect(s.annotations.length).toBe(2);
    expect(run(s, { type: "deleteAnnotation", index: 0 }).annotations.length).toBe(1);
  });

  it("ANN-06 delete removes by index", () => {
    const s = run(
      ready(),
      { type: "addAnnotation" },
      { type: "setForm", patch: { id: "99" } },
      { type: "addAnnotation" },
      { type: "deleteAnnotation", index: 0 },
    );
    expect(s.annotations.map((a) => a.id)).toEqual(["99"]);
  });

  it("SCR-20 saved row label format", () => {
    const s = run(ready(), { type: "setForm", patch: { flagged: true, polarity: "-" } }, { type: "addAnnotation" });
    expect(savedRowLabel(s.annotations[0]!)).toBe(
      "ID: 87, Polarity: -, Confidence: 3, Flagged Bad: True",
    );
    const t = run(ready(), { type: "addAnnotation" });
    expect(savedRowLabel(t.annotations[0]!)).toBe(
      "ID: 87, Polarity: +, Confidence: 3, Flagged Bad: False",
    );
  });

  it("form is not reset after save within a drawing", () => {
    const s = run(ready(), { type: "setForm", patch: { flagged: true } }, { type: "addAnnotation" }, { type: "saved" });
    expect(s.form.id).toBe("87");
    expect(s.form.trueChs).toBe("1");
    expect(s.form.flagged).toBe(true);
    expect(s.dirty).toBe(false);
  });

  it("IMP-03 highlight a saved row's mask", () => {
    const s = run(ready(), { type: "addAnnotation" }, { type: "highlight", index: 0 });
    expect(s.highlightId).toBe("m1");
    expect(run(s, { type: "highlight", index: null }).highlightId).toBeNull();
  });
});

describe("drawing change", () => {
  const dirty = (): AppState =>
    run(
      loaded(),
      { type: "click", ids: ["m1"] },
      { type: "setForm", patch: { id: "9", trueChs: "2", noCh: true, confidence: "1", polarity: "-", flagged: true } },
      { type: "addAnnotation" },
    );

  it("NAV-09 drawing change resets form", () => {
    const s = run(dirty(), { type: "loaded", drawing: drawing({ index: 1 }), total: 3 });
    expect(s.form).toMatchObject({ noCh: false, trueChs: "", id: "", flagged: false });
    expect(s.annotations).toEqual([]);
    expect(s.dirty).toBe(false);
  });

  it("NAV-09 confidence and polarity back to defaults", () => {
    const s = run(dirty(), { type: "loaded", drawing: drawing({ index: 1 }), total: 3 });
    expect(s.form.confidence).toBe("3");
    expect(s.form.polarity).toBe("+");
  });

  it("NAV-07 previous loads existing annotation", () => {
    const existing = {
      annotations: [
        { mask: mask("m1"), confidence: "4" as const, id: "12", polarity: "-" as const, flagged: false },
      ],
      true_chs: 1,
      quality: "Good" as const,
      elapsed_seconds: 12,
    };
    const s = run(initialState(), { type: "loaded", drawing: drawing({ existing }), total: 3 });
    expect(s.annotations).toHaveLength(1);
    expect(s.form.trueChs).toBe("1");
    expect(s.dirty).toBe(false);
  });

  it("existing file with zero annotations restores the no-CH box", () => {
    const existing = { annotations: [], true_chs: 0, quality: "Good" as const, elapsed_seconds: 3 };
    const s = run(initialState(), { type: "loaded", drawing: drawing({ existing }), total: 3 });
    expect(s.form.noCh).toBe(true);
    expect(s.form.trueChs).toBe("0");
  });

  it("NAV-06 finished state", () => {
    const s = run(loaded(), { type: "finished" });
    expect(s.finished).toBe(true);
  });

  it("no-CH sets empty true chs to 0", () => {
    const s = run(loaded(), { type: "setForm", patch: { noCh: true } });
    expect(s.form.trueChs).toBe("0");
    expect(s.dirty).toBe(true);
  });
});

describe("progress", () => {
  it("IMP-02 progress k of n", () => {
    expect(progressText(initialState())).toBe("0 of 0");
    expect(progressText(loaded({ index: 0 }, 3))).toBe("1 of 3");
    expect(progressText(loaded({ index: 2 }, 3))).toBe("3 of 3");
  });
  it("mask label", () => {
    expect(maskLabel("m12")).toBe("Mask 12");
    expect(maskLabel("d2")).toBe("Mask d2");
  });
});

describe("toSaveRequest", () => {
  const withAnn = (flagged = false): AppState =>
    run(
      loaded(),
      { type: "click", ids: ["m1"] },
      { type: "setForm", patch: { id: "87", trueChs: "1", flagged } },
      { type: "addAnnotation" },
    );

  it("SAV-04 counts are ints, annotation fields are strings and bool", () => {
    const r = toSaveRequest(withAnn(), 12.5);
    expect(r).toMatchObject({
      true_chs: 1,
      no_ch: false,
      elapsed_seconds: 12.5,
      annotations: [{ mask_id: "m1", id: "87", confidence: "3", polarity: "+", flagged: false }],
    });
  });

  it("SAV-06 quality good bad", () => {
    expect(toSaveRequest(withAnn(false), 0).quality).toBe("Good");
    expect(toSaveRequest(withAnn(true), 0).quality).toBe("Bad");
  });

  it("SAV-06 quality good when empty", () => {
    const s = run(loaded(), { type: "setForm", patch: { noCh: true } });
    const r = toSaveRequest(s, 0);
    expect(r.quality).toBe("Good");
    expect(r.no_ch).toBe(true);
    expect(r.true_chs).toBe(0);
    expect(r.annotations).toEqual([]);
  });
});

describe("timer", () => {
  it("NAV-10 timer pauses when hidden", () => {
    let t = 0;
    const timer = createTimer(() => t);
    timer.start();
    t = 5000;
    timer.pause();
    t = 60_000;
    expect(timer.seconds()).toBe(5);
    timer.resume();
    t = 63_000;
    expect(timer.seconds()).toBe(8);
  });

  it("start resets", () => {
    let t = 0;
    const timer = createTimer(() => t);
    timer.start();
    t = 4000;
    timer.start();
    t = 5000;
    expect(timer.seconds()).toBe(1);
  });
});

describe("save status (three states)", () => {
  it("IMP-02 not annotated yet: fresh drawing, nothing pending", () => {
    const s = loaded();
    expect(saveStatus(s)).toBe("none");
    expect(saveStatusText("none")).toBe("Not annotated yet");
  });

  it("IMP-02 unsaved changes once an annotation or no-CH edit is pending", () => {
    const withAnn = run(loaded(), { type: "click", ids: ["m0"] }, { type: "addAnnotation" });
    expect(saveStatus(withAnn)).toBe("unsaved");
    expect(saveStatus(run(loaded(), { type: "setForm", patch: { noCh: true } }))).toBe("unsaved");
    expect(saveStatusText("unsaved")).toBe("Unsaved changes");
  });

  it("IMP-02 saved only after a save, or when an existing annotation was loaded", () => {
    const s = run(loaded(), { type: "setForm", patch: { noCh: true } }, { type: "saved" });
    expect(saveStatus(s)).toBe("saved");
    expect(saveStatusText("saved")).toBe("Saved");
    const existing = { annotations: [], true_chs: 0, quality: "Good" as const, elapsed_seconds: 1 };
    expect(saveStatus(run(initialState(), { type: "loaded", drawing: drawing({ existing }), total: 3 }))).toBe("saved");
  });

  it("IMP-02 editing a saved drawing makes it unsaved again; a new drawing resets to none", () => {
    const saved = run(loaded(), { type: "setForm", patch: { noCh: true } }, { type: "saved" });
    expect(saveStatus(run(saved, { type: "setForm", patch: { trueChs: "2" } }))).toBe("unsaved");
    expect(saveStatus(run(saved, { type: "loaded", drawing: drawing({ index: 1 }), total: 3 }))).toBe("none");
  });

  it("IMP-02 before any drawing is loaded there is nothing to report", () => {
    expect(saveStatus(initialState())).toBe("none");
  });
});
