import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi, type MockedObject } from "vitest";
import { App } from "./App";
import { ApiError, type Api } from "@/lib/api";
import type { DrawingPayload, MaskPayload } from "@/lib/types";

const sq = (x: number, y: number, s: number) =>
  [[x, y], [x + s, y], [x + s, y + s], [x, y + s]] as [number, number][];

const mask = (id: string, area: number, x: number, y: number, s: number): MaskPayload => ({
  id,
  area,
  predicted_iou: 0.9,
  derived: id.startsWith("d"),
  bbox: [x, y, s, s],
  polygons: [sq(x, y, s)],
});

const drawing = (index: number, over: Partial<DrawingPayload> = {}): DrawingPayload => ({
  index,
  name: `boul_neutl_fd_2017010${index + 1}_0330.jpg`,
  year: "2017",
  date: `2017-01-0${index + 1}`,
  time: "03:30",
  width: 800,
  height: 600,
  display_width: 400,
  display_height: 300,
  scale: 2,
  image_url: `/api/drawings/${index}/image`,
  masks: [mask("m0", 9000, 0, 0, 300), mask("m1", 2500, 100, 100, 100), mask("m2", 3600, 320, 20, 60)],
  existing: null,
  warnings: [],
  ...over,
});

function makeApi(over: Partial<Record<keyof Api, unknown>> = {}) {
  const api = {
    url: (p: string) => p,
    session: vi.fn(async () => ({ total: 3, done: 0, config: { min_area: 1, max_area: 2 }, current: null })),
    next: vi.fn(async (from: number | null) => ({ drawing: drawing(from === null ? 0 : from + 1) })),
    previous: vi.fn(async (from: number) => ({ drawing: drawing(Math.max(0, from - 1)) })),
    drawing: vi.fn(),
    merge: vi.fn(async () => ({ mask: mask("d1", 12000, 0, 0, 380) })),
    subtract: vi.fn(async () => ({ mask: mask("d2", 100, 0, 0, 10) })),
    save: vi.fn(async () => ({ saved: true as const, npz: "a", json: "b", warnings: [] })),
    ...over,
  };
  return api as unknown as MockedObject<Api>;
}

beforeEach(() => {
  // Classic is the default UI; the suites below that test the modern layout ask for it explicitly.
  window.history.pushState({}, "", "/?ui=modern");
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockReturnValue({
    left: 0, top: 0, width: 400, height: 300, right: 400, bottom: 300, x: 0, y: 0, toJSON: () => ({}),
  });
  localStorage.clear();
});

async function start(api = makeApi()) {
  render(<App api={api} />);
  await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
  await screen.findByTestId("canvas");
  return api;
}

const clickAt = (x: number, y: number) => {
  const c = screen.getByTestId("canvas");
  fireEvent.pointerDown(c, { clientX: x, clientY: y, button: 0 });
  fireEvent.pointerUp(c, { clientX: x, clientY: y, button: 0 });
};
const info = () => screen.getByTestId("info").textContent;

describe("start and navigation", () => {
  it("SCR-02 starts blank until first Next", async () => {
    render(<App api={makeApi()} />);
    expect(screen.getByTestId("canvas-empty")).toHaveTextContent("Press Next Drawing");
    expect(screen.queryByTestId("canvas")).toBeNull();
    await screen.findByText("0 of 3");
  });

  it("NAV-01 first Next loads the first drawing; IMP-02 status bar", async () => {
    const api = await start();
    expect(api.next).toHaveBeenCalledWith(null);
    expect(screen.getByTestId("progress")).toHaveTextContent("1 of 3");
    expect(screen.getByTestId("filename")).toHaveTextContent("boul_neutl_fd_20170101_0330.jpg");
  });

  it("SCR-01 title heading", () => {
    render(<App api={makeApi()} />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Synoptic Map Viewer");
  });

  it("NAV-06 done state at end", async () => {
    const api = makeApi({ next: vi.fn(async (f: number | null) => (f === null ? { drawing: drawing(0) } : { finished: true })) });
    await start(api);
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
    await userEvent.click(await screen.findByRole("button", { name: "Mark no coronal holes" }));
    expect(await screen.findByTestId("done")).toBeInTheDocument();
  });

  it("DAT-13/ERR-01 unopenable drawing: show the error and continue with the next one", async () => {
    const next = vi
      .fn()
      .mockRejectedValueOnce(new ApiError(422, "no_mask_file", "No SAM mask file for 2017-01-01", 0))
      .mockResolvedValueOnce({ drawing: drawing(1) });
    const api = makeApi({ next });
    render(<App api={api} />);
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
    await screen.findByTestId("canvas");
    expect(next).toHaveBeenNthCalledWith(1, null);
    expect(next).toHaveBeenNthCalledWith(2, 0);
    expect(screen.getByTestId("progress")).toHaveTextContent("2 of 3");
    expect(screen.getByTestId("toast")).toHaveTextContent("No SAM mask file for 2017-01-01");
  });

  it("ERR-01 stops instead of looping when the server reports no progress", async () => {
    const next = vi.fn().mockRejectedValue(new ApiError(422, "bad_image", "Cannot open drawing", 0));
    render(<App api={makeApi({ next })} />);
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
    await screen.findByRole("alert");
    expect(next.mock.calls.length).toBeLessThanOrEqual(3);
  });

  it("DAT-12 server warnings are shown in a banner", async () => {
    const api = makeApi({ next: vi.fn(async () => ({ drawing: drawing(0, { warnings: ["Two mask files share this date"] }) })) });
    await start(api);
    expect(screen.getByRole("note")).toHaveTextContent("Two mask files share this date");
  });
});

describe("selection", () => {
  it("SEL-01/03 click selects the bottom-most mask and hides all masks", async () => {
    await start();
    expect(screen.getByTestId("canvas")).toHaveAttribute("data-show-masks", "true");
    clickAt(150, 150);
    expect(screen.getByTestId("canvas")).toHaveAttribute("data-show-masks", "false");
    expect(screen.getByTestId("canvas")).toHaveAttribute("data-selected", "m0");
    expect(info()).toBe("Mask 0 selected: Area=9000");
  });

  it("SEL-07 d cycles overlapping masks", async () => {
    await start();
    clickAt(150, 150);
    fireEvent.keyDown(window, { key: "d" });
    expect(info()).toBe("Mask 1 selected: Area=2500");
    fireEvent.keyDown(window, { key: "D" });
    expect(info()).toBe("Mask 0 selected: Area=9000");
  });

  it("SEL-06 click on empty area shows None", async () => {
    await start();
    clickAt(390, 290);
    expect(info()).toBe("None");
  });

  it("SEL-10 space shows all masks again", async () => {
    await start();
    clickAt(150, 150);
    fireEvent.keyDown(window, { key: " " });
    expect(screen.getByTestId("canvas")).toHaveAttribute("data-show-masks", "true");
    expect(info()).toBe("Click on a mask to select it.");
  });

  it("KEY-05 right click does nothing", async () => {
    await start();
    const c = screen.getByTestId("canvas");
    fireEvent.pointerDown(c, { clientX: 150, clientY: 150, button: 2 });
    fireEvent.pointerUp(c, { clientX: 150, clientY: 150, button: 2 });
    expect(info()).toBe("Click on a mask to select it.");
  });
});

describe("keyboard focus rules", () => {
  it("KEY-02 typing d in the ID field does not cycle", async () => {
    await start();
    clickAt(150, 150);
    const id = screen.getByLabelText("ID");
    id.focus();
    fireEvent.keyDown(id, { key: "d", bubbles: true });
    expect(info()).toBe("Mask 0 selected: Area=9000");
  });

  it("KEY-03 space on a focused button does not redraw", async () => {
    await start();
    clickAt(150, 150);
    const btn = screen.getByRole("button", { name: "Save Coronal Hole" });
    btn.focus();
    fireEvent.keyDown(btn, { key: " ", bubbles: true });
    expect(screen.getByTestId("canvas")).toHaveAttribute("data-show-masks", "false");
    fireEvent.keyDown(document.body, { key: " ", bubbles: true });
    expect(screen.getByTestId("canvas")).toHaveAttribute("data-show-masks", "true");
  });
});

describe("annotate", () => {
  async function annotate(id = "87") {
    clickAt(150, 150);
    fireEvent.keyDown(window, { key: "d" }); // m1
    await userEvent.type(screen.getByLabelText("ID"), id);
    await userEvent.type(screen.getByLabelText("True CHs"), "1");
    await userEvent.click(screen.getByRole("button", { name: "Save Coronal Hole" }));
  }

  it("ANN-02 save without selection is blocked with message", async () => {
    await start();
    await userEvent.click(screen.getByRole("button", { name: "Save Coronal Hole" }));
    expect(await screen.findByTestId("toast")).toHaveTextContent("No mask selected");
  });

  it("ANN-01/SCR-20 save adds a row with the exact label", async () => {
    await start();
    await annotate();
    const list = screen.getByTestId("saved-list");
    expect(within(list).getAllByRole("listitem")).toHaveLength(1);
    expect(list).toHaveTextContent("ID: 87, Polarity: +, Confidence: 3, Flagged Bad: False");
    expect(screen.getByTestId("saved-count")).toHaveValue("1");
  });

  it("SCR-11/14 digits only inputs", async () => {
    await start();
    const t = screen.getByLabelText("True CHs");
    await userEvent.type(t, "1a2");
    expect(t).toHaveValue("12");
  });

  it("ANN-06 delete row updates saved count", async () => {
    await start();
    await annotate();
    await userEvent.click(screen.getByRole("button", { name: "Delete saved coronal hole 1" }));
    expect(screen.getByTestId("saved-count")).toHaveValue("0");
  });

  it("SCR-10 no-CH checkbox sets true CHs to 0", async () => {
    await start();
    await userEvent.click(screen.getByLabelText("No Coronal Holes"));
    expect(screen.getByLabelText("True CHs")).toHaveValue("0");
  });

  it("IMP-03 row click highlights, click again clears", async () => {
    await start();
    await annotate();
    const row = within(screen.getByTestId("saved-list")).getByRole("listitem");
    await userEvent.click(row);
    expect(row).toHaveClass("active");
    await userEvent.click(row);
    expect(row).not.toHaveClass("active");
  });

  it("IMP-02 status dot is three-state with accurate text", async () => {
    await start();
    expect(screen.getByTestId("save-dot")).toHaveAttribute("aria-label", "not annotated yet");
    expect(screen.getByTestId("save-state")).toHaveTextContent("Not annotated yet");
    await annotate();
    expect(screen.getByTestId("save-dot")).toHaveAttribute("aria-label", "unsaved changes");
    expect(screen.getByTestId("save-state")).toHaveTextContent("Unsaved changes");
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" })); // saves, loads a fresh one
    await screen.findByText("2 of 3");
    expect(screen.getByTestId("save-state")).toHaveTextContent("Not annotated yet");
  });

  it("IMP-02 a drawing loaded with an existing annotation reads Saved", async () => {
    const existing = { annotations: [], true_chs: 0, quality: "Good" as const, elapsed_seconds: 1 };
    await start(makeApi({ next: vi.fn(async () => ({ drawing: drawing(0, { existing }) })) }));
    expect(screen.getByTestId("save-state")).toHaveTextContent("Saved");
    expect(screen.getByTestId("save-dot")).toHaveAttribute("aria-label", "all changes saved");
  });
});

describe("saving and Next/Previous", () => {
  it("NAV-02/SAV-04 Next saves with the contract body then advances", async () => {
    const api = await start();
    clickAt(150, 150);
    await userEvent.type(screen.getByLabelText("ID"), "5");
    await userEvent.type(screen.getByLabelText("True CHs"), "1");
    await userEvent.click(screen.getByRole("button", { name: "Save Coronal Hole" }));
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
    await waitFor(() => expect(api.next).toHaveBeenCalledTimes(2));
    expect(api.save).toHaveBeenCalledWith(0, expect.objectContaining({
      true_chs: 1,
      no_ch: false,
      quality: "Good",
      annotations: [{ mask_id: "m0", id: "5", confidence: "3", polarity: "+", flagged: false }],
    }));
    expect(api.next).toHaveBeenLastCalledWith(0);
    expect(await screen.findByText("2 of 3")).toBeInTheDocument();
    expect(screen.getByTestId("saved-count")).toHaveValue("0");
    expect(screen.getByLabelText("True CHs")).toHaveValue("");
  });

  it("SAV-05 annotations without true CHs block Next", async () => {
    const api = await start();
    clickAt(150, 150);
    await userEvent.click(screen.getByRole("button", { name: "Save Coronal Hole" }));
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
    expect(await screen.findByTestId("toast")).toHaveTextContent("true number of coronal holes");
    expect(api.save).not.toHaveBeenCalled();
    expect(api.next).toHaveBeenCalledTimes(1);
  });

  it("SAV-03 Next with nothing prompts; skip does not save", async () => {
    const api = await start();
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toBeInTheDocument();
    await userEvent.click(within(dialog).getByRole("button", { name: "Skip without saving" }));
    await waitFor(() => expect(api.next).toHaveBeenCalledTimes(2));
    expect(api.save).not.toHaveBeenCalled();
  });

  it("SAV-03 prompt: cancel stays on the drawing", async () => {
    const api = await start();
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
    await userEvent.click(await screen.findByRole("button", { name: "Cancel" }));
    expect(api.next).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("SAV-03 prompt: mark no CH saves an empty selection", async () => {
    const api = await start();
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
    await userEvent.click(await screen.findByRole("button", { name: "Mark no coronal holes" }));
    await waitFor(() => expect(api.save).toHaveBeenCalled());
    expect(api.save).toHaveBeenCalledWith(0, expect.objectContaining({ no_ch: true, true_chs: 0, annotations: [] }));
  });

  it("NAV-07 Previous saves when there is data, then loads the previous drawing", async () => {
    const api = makeApi();
    api.next.mockImplementation(async () => ({ drawing: drawing(1) }));
    render(<App api={api} />);
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
    await screen.findByTestId("canvas");
    await userEvent.click(screen.getByLabelText("No Coronal Holes"));
    await userEvent.click(screen.getByRole("button", { name: "Previous Drawing" }));
    await waitFor(() => expect(api.previous).toHaveBeenCalledWith(1));
    expect(api.save).toHaveBeenCalledWith(1, expect.objectContaining({ no_ch: true }));
  });

  it("NAV-07 Previous with nothing goes back without a prompt", async () => {
    const api = makeApi();
    api.next.mockImplementation(async () => ({ drawing: drawing(1) }));
    render(<App api={api} />);
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
    await screen.findByTestId("canvas");
    await userEvent.click(screen.getByRole("button", { name: "Previous Drawing" }));
    await waitFor(() => expect(api.previous).toHaveBeenCalled());
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("NAV-07 existing annotation is shown after Previous", async () => {
    const existing = {
      annotations: [{ mask: mask("m1", 2500, 100, 100, 100), confidence: "4" as const, id: "12", polarity: "-" as const, flagged: false }],
      true_chs: 1,
      quality: "Good" as const,
      elapsed_seconds: 3,
    };
    const api = makeApi({ next: vi.fn(async () => ({ drawing: drawing(0, { existing }) })) });
    await start(api);
    expect(screen.getByTestId("saved-list")).toHaveTextContent("ID: 12, Polarity: -, Confidence: 4");
    expect(screen.getByLabelText("True CHs")).toHaveValue("1");
  });

  it("IMP-10 N key goes next", async () => {
    const api = await start();
    fireEvent.keyDown(window, { key: "n" });
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    expect(api.next).toHaveBeenCalledTimes(1);
  });

  it("ERR-02/SAV-20 api failure shows an error toast", async () => {
    const api = makeApi({ next: vi.fn(async () => { throw new ApiError(0, "network", "Cannot reach the CHASM server."); }) });
    render(<App api={api} />);
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Cannot reach the CHASM server.");
  });

  it("SAV-20 save failure keeps the drawing and shows the message", async () => {
    const api = makeApi({ save: vi.fn(async () => { throw new ApiError(500, "save_failed", "Disk full"); }) });
    await start(api);
    await userEvent.click(screen.getByLabelText("No Coronal Holes"));
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Disk full");
    expect(api.next).toHaveBeenCalledTimes(1);
  });

  it("KEY-07 beforeunload is prevented only when there are unsaved changes", async () => {
    await start();
    const clean = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(clean);
    expect(clean.defaultPrevented).toBe(false);
    await userEvent.click(screen.getByLabelText("No Coronal Holes"));
    const dirty = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(dirty);
    expect(dirty.defaultPrevented).toBe(true);
  });
});

describe("merge and subtract", () => {
  async function queueTwo() {
    clickAt(150, 150); // m0 bottom-most
    fireEvent.keyDown(window, { key: "m" });
    clickAt(350, 50); // m2
    fireEvent.keyDown(window, { key: "M" });
  }

  it("MRG-01/SCR-06 M queues masks with rows showing mask id", async () => {
    await start();
    await queueTwo();
    const rows = within(screen.getByTestId("merge-list")).getAllByRole("listitem");
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent("1. Mask 0 selected to merge.");
    expect(rows[1]).toHaveTextContent("2. Mask 2 selected to merge.");
    expect(screen.getByTestId("subtract-hint")).toHaveTextContent("Mask 0 minus Mask 2");
  });

  it("MRG-03 remove queued row", async () => {
    await start();
    await queueTwo();
    await userEvent.click(screen.getByRole("button", { name: "Remove Mask 0 selected to merge." }));
    expect(within(screen.getByTestId("merge-list")).getAllByRole("listitem")).toHaveLength(1);
  });

  it("MRG-04/06/07 merge calls the api, replaces operands, clears the queue", async () => {
    const api = await start();
    await queueTwo();
    await userEvent.click(screen.getByRole("button", { name: "Merge Selected Masks" }));
    await waitFor(() => expect(api.merge).toHaveBeenCalledWith(0, ["m0", "m2"]));
    await waitFor(() => expect(within(screen.getByTestId("merge-list")).queryAllByRole("listitem")).toHaveLength(0));
    expect(screen.getByTestId("canvas")).toHaveAttribute("data-show-masks", "true");
    clickAt(10, 10); // the new merged mask covers the corner
    expect(info()).toMatch(/Mask (d1|0) selected/);
  });

  it("MRG-08 merge with one mask shows message and does not call the api", async () => {
    const api = await start();
    clickAt(150, 150);
    fireEvent.keyDown(window, { key: "m" });
    await userEvent.click(screen.getByRole("button", { name: "Merge Selected Masks" }));
    expect(await screen.findByTestId("toast")).toHaveTextContent("Need at least two masks to merge.");
    expect(api.merge).not.toHaveBeenCalled();
  });

  it("MRG-05 S subtracts exactly two", async () => {
    const api = await start();
    await queueTwo();
    fireEvent.keyDown(window, { key: "s" });
    await waitFor(() => expect(api.subtract).toHaveBeenCalledWith(0, ["m0", "m2"]));
  });

  it("MRG-08 subtract with one mask shows message", async () => {
    const api = await start();
    clickAt(150, 150);
    fireEvent.keyDown(window, { key: "m" });
    fireEvent.keyDown(window, { key: "s" });
    expect(await screen.findByTestId("toast")).toHaveTextContent("Can only subtract two masks.");
    expect(api.subtract).not.toHaveBeenCalled();
  });

  it("ERR-06 server 422 on empty result shows its message", async () => {
    const api = makeApi({ subtract: vi.fn(async () => { throw new ApiError(422, "empty_result", "The result is empty."); }) });
    await start(api);
    await queueTwo();
    fireEvent.keyDown(window, { key: "s" });
    expect(await screen.findByRole("alert")).toHaveTextContent("The result is empty.");
  });
});

describe("improvements", () => {
  it("IMP-01 legend lists the four shortcuts", () => {
    render(<App api={makeApi()} />);
    const legend = screen.getByTestId("legend");
    for (const k of ["D", "M", "S", "Space"]) expect(within(legend).getByText(k)).toBeInTheDocument();
  });

  it("IMP-08 theme toggle cycles and persists", async () => {
    render(<App api={makeApi()} />);
    const btn = screen.getByTestId("theme-toggle");
    await userEvent.click(btn);
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect(localStorage.getItem("chasm-theme")).toBe("dark");
    await userEvent.click(btn);
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
    await userEvent.click(btn);
    expect(document.documentElement.hasAttribute("data-theme")).toBe(false);
  });

  it("IMP-09 (dropped) no opacity slider in modern mode", async () => {
    render(<App api={makeApi()} />);
    await screen.findByRole("button", { name: "Switch to Classic UI" });
    expect(screen.queryByLabelText("Mask opacity")).toBeNull();
    expect(screen.queryByRole("slider")).toBeNull();
  });

  it("IMP-07 zoom buttons change zoom and reset", async () => {
    await start();
    const c = screen.getByTestId("canvas");
    await userEvent.click(screen.getByRole("button", { name: "Zoom in" }));
    expect(Number(c.getAttribute("data-zoom"))).toBeGreaterThan(1);
    await userEvent.click(screen.getByRole("button", { name: "Reset zoom" }));
    expect(c.getAttribute("data-zoom")).toBe("1");
  });
});


describe("classic mode", () => {
  const goClassic = () => window.history.pushState({}, "", "/?ui=classic");
  afterEach(() => {
    window.history.pushState({}, "", "/");
    document.title = "";
  });

  async function startClassic(api = makeApi()) {
    goClassic();
    render(<App api={api} />);
    await screen.findByRole("button", { name: "Switch to Modern UI" });
    await userEvent.click(screen.getByRole("button", { name: "Next Drawing" }));
    await screen.findByTestId("canvas");
    return api;
  }

  it("CLS-05 the exact Tk labels exist", async () => {
    await startClassic();
    expect(screen.getByText("Coronal Hole Masks")).toBeInTheDocument();
    for (const name of [
      "Previous Drawing", "Next Drawing", "Save Coronal Hole", "Select for Merge", "Merge Selected Masks",
    ]) {
      expect(screen.getByRole("button", { name })).toBeInTheDocument();
    }
    for (const label of ["No Coronal Holes", "True CHs:", "Saved CHs:", "ID:", "Confidence:", "Polarity:", "Flag Bad"]) {
      expect(screen.getByLabelText(label)).toBeInTheDocument();
    }
    expect(screen.getByText("Saved Coronal Holes")).toBeInTheDocument();
  });

  it("CLS-06 modern-only chrome is absent", async () => {
    await startClassic();
    expect(screen.queryByRole("heading", { level: 1 })).toBeNull();
    expect(screen.queryByTestId("status")).toBeNull();
    expect(screen.queryByTestId("legend")).toBeNull();
    expect(screen.queryByRole("button", { name: "Zoom in" })).toBeNull();
    expect(screen.queryByLabelText("Mask opacity")).toBeNull();
    expect(screen.queryByTestId("theme-toggle")).toBeNull();
  });

  it("CLS-07 saved row text format", async () => {
    await startClassic();
    clickAt(150, 150);
    await userEvent.type(screen.getByLabelText("ID:"), "63");
    await userEvent.type(screen.getByLabelText("True CHs:"), "1");
    await userEvent.selectOptions(screen.getByLabelText("Confidence:"), "2");
    await userEvent.selectOptions(screen.getByLabelText("Polarity:"), "-");
    await userEvent.click(screen.getByRole("button", { name: "Save Coronal Hole" }));
    expect(screen.getByTestId("saved-list")).toHaveTextContent("ID: 63, Polarity: -, Confidence: 2, Flagged Bad: False");
    expect(screen.getByTestId("saved-count")).toHaveValue("1");
  });

  it("CLS-08 the small '-' button deletes the row", async () => {
    await startClassic();
    clickAt(150, 150);
    await userEvent.click(screen.getByRole("button", { name: "Save Coronal Hole" }));
    const del = screen.getByRole("button", { name: "Delete saved coronal hole 1" });
    expect(del).toHaveTextContent("-");
    await userEvent.click(del);
    expect(within(screen.getByTestId("saved-list")).queryAllByRole("listitem")).toHaveLength(0);
  });

  it("CLS-09 selected mask thumbnail box", async () => {
    await startClassic();
    expect(screen.getByTestId("selected-thumb")).toBeInTheDocument();
    clickAt(150, 150);
    expect(screen.getByTestId("selected-thumb").querySelector("canvas")).not.toBeNull();
  });

  it("CLS-10 toggle switches live, persists, and switches back", async () => {
    await startClassic();
    await userEvent.click(screen.getByRole("button", { name: "Switch to Modern UI" }));
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Synoptic Map Viewer");
    expect(localStorage.getItem("chasm-ui")).toBe("modern");
    await userEvent.click(screen.getByRole("button", { name: "Switch to Classic UI" }));
    expect(screen.queryByRole("heading", { level: 1 })).toBeNull();
    expect(localStorage.getItem("chasm-ui")).toBe("classic");
    expect(screen.getByTestId("saved-count")).toBeInTheDocument(); // state survived both switches
  });

  it("CLS-10 state is kept across a switch", async () => {
    await startClassic();
    clickAt(150, 150);
    await userEvent.click(screen.getByRole("button", { name: "Save Coronal Hole" }));
    await userEvent.click(screen.getByRole("button", { name: "Switch to Modern UI" }));
    expect(screen.getByTestId("saved-list")).toHaveTextContent("ID: , Polarity: +");
    expect(screen.getByTestId("progress")).toHaveTextContent("1 of 3");
  });

  it("CLS-11 the query param beats a stored preference; storage is used otherwise", async () => {
    localStorage.setItem("chasm-ui", "modern");
    goClassic();
    render(<App api={makeApi()} />);
    await screen.findByRole("button", { name: "Switch to Modern UI" });
    expect(localStorage.getItem("chasm-ui")).toBe("modern"); // forcing does not overwrite
  });

  it("CLS-23 classic is the default with nothing stored and no query", async () => {
    window.history.pushState({}, "", "/");
    render(<App api={makeApi()} />);
    await screen.findByRole("button", { name: "Switch to Modern UI" });
    expect(screen.queryByRole("heading", { level: 1 })).toBeNull();
  });

  it("CLS-23 a stored modern preference applies without a query", async () => {
    window.history.pushState({}, "", "/");
    localStorage.setItem("chasm-ui", "modern");
    render(<App api={makeApi()} />);
    expect(await screen.findByRole("button", { name: "Switch to Classic UI" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Synoptic Map Viewer");
  });

  it("CLS-12 status and the saved mark live in document.title", async () => {
    await startClassic();
    await waitFor(() => expect(document.title).toBe("CHASM - 1 of 3 boul_neutl_fd_20170101_0330.jpg"));
    await userEvent.click(screen.getByLabelText("No Coronal Holes"));
    await waitFor(() => expect(document.title).toBe("CHASM - 1 of 3 boul_neutl_fd_20170101_0330.jpg *"));
    await userEvent.click(screen.getByRole("button", { name: "Switch to Modern UI" }));
    await waitFor(() => expect(document.title).toBe("Synoptic Map Viewer"));
  });

  it("CLS-13 behaviour is the same: D cycles, Space redraws, Enter saves", async () => {
    await startClassic();
    clickAt(150, 150);
    fireEvent.keyDown(window, { key: "d" });
    expect(screen.getByTestId("canvas")).toHaveAttribute("data-selected", "m1");
    fireEvent.keyDown(window, { key: "Enter" });
    expect(screen.getByTestId("saved-count")).toHaveValue("1");
    fireEvent.keyDown(window, { key: " " });
    expect(screen.getByTestId("canvas")).toHaveAttribute("data-show-masks", "true");
  });

  it("CLS-15 errors still show", async () => {
    const api = makeApi({ next: vi.fn(async () => { throw new ApiError(0, "network", "Cannot reach the CHASM server."); }) });
    goClassic();
    render(<App api={api} />);
    await userEvent.click(await screen.findByRole("button", { name: "Next Drawing" }));
    expect(await screen.findByTestId("toast")).toHaveTextContent("Cannot reach the CHASM server.");
  });
});
