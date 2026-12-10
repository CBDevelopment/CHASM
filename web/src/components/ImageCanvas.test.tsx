import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ImageCanvas, type ImageCanvasProps } from "./ImageCanvas";
import { MASK_FILL_ALPHA, maskColor } from "@/lib/colors";
import type { DrawingPayload, MaskPayload } from "@/lib/types";

const sq = (x: number, y: number, s: number) => [[x, y], [x + s, y], [x + s, y + s], [x, y + s]] as [number, number][];
const mask = (id: string, x: number, y: number, s: number): MaskPayload => ({
  id, area: s * s, predicted_iou: 0.9, derived: false, bbox: [x, y, s, s], polygons: [sq(x, y, s)],
});
const drawing: DrawingPayload = {
  index: 0, name: "d.jpg", year: "2017", date: "2017-01-01", time: null, width: 800, height: 600,
  display_width: 400, display_height: 300, scale: 2, image_url: "/i.jpg", masks: [], existing: null, warnings: [],
};
const masks = [mask("m0", 0, 0, 300), mask("m1", 100, 100, 100), mask("m2", 320, 20, 60)];

function fakeContext() {
  const calls: Record<string, number> = {};
  const count = (n: string) => vi.fn(() => void (calls[n] = (calls[n] ?? 0) + 1));
  const ctx: Record<string, unknown> = {};
  for (const n of ["setTransform", "clearRect", "drawImage", "beginPath", "moveTo", "lineTo", "closePath", "fill", "stroke", "setLineDash", "save", "restore"]) {
    ctx[n] = count(n);
  }
  return { ctx: ctx as unknown as CanvasRenderingContext2D, calls };
}

let fake: ReturnType<typeof fakeContext>;
beforeEach(() => {
  fake = fakeContext();
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation((() => fake.ctx) as never);
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockReturnValue({
    left: 0, top: 0, width: 400, height: 300, right: 400, bottom: 300, x: 0, y: 0, toJSON: () => ({}),
  });
});
afterEach(() => vi.restoreAllMocks());

const baseProps = (over: Partial<ImageCanvasProps> = {}): ImageCanvasProps => ({
  drawing, imageUrl: "/i.jpg", masks, showMasks: true, selectedId: null, highlight: null,
  onPick: vi.fn(), ...over,
});

describe("ImageCanvas painting", () => {
  it("RND-01 paints every mask once on mount", () => {
    render(<ImageCanvas {...baseProps()} />);
    expect(fake.calls.fill).toBe(masks.length);
  });

  it("RND-01 mask fills are drawn at MASK_FILL_ALPHA (50%), outlines opaque", () => {
    const alphas: number[] = [];
    const ctx = fake.ctx as unknown as Record<string, unknown>;
    Object.defineProperty(ctx, "globalAlpha", { configurable: true, set: (v) => alphas.push(v as number), get: () => 1 });
    render(<ImageCanvas {...baseProps()} />);
    expect(MASK_FILL_ALPHA).toBe(0.5);
    expect(alphas.filter((a) => a !== 1)).toEqual(masks.map(() => MASK_FILL_ALPHA));
    expect(alphas.filter((a) => a === 1).length).toBe(masks.length);
  });

  it("PERF-01 moving the pointer neither repaints nor re-renders", () => {
    render(<ImageCanvas {...baseProps()} />);
    const stage = screen.getByTestId("canvas");
    const before = { ...fake.calls };
    for (let i = 0; i < 200; i++) {
      fireEvent.pointerMove(stage, { clientX: i, clientY: (i * 7) % 300 });
    }
    expect(fake.calls).toEqual(before);
  });

  it("PERF-01 dragging (button held) does not repaint either when not zoomed", () => {
    render(<ImageCanvas {...baseProps()} />);
    const stage = screen.getByTestId("canvas");
    fireEvent.pointerDown(stage, { clientX: 10, clientY: 10, button: 0 });
    const before = { ...fake.calls };
    for (let i = 0; i < 100; i++) fireEvent.pointerMove(stage, { clientX: 10 + i, clientY: 10 + i });
    fireEvent.pointerUp(stage, { clientX: 110, clientY: 110, button: 0 });
    expect(fake.calls).toEqual(before);
  });

  it("PERF-02 an unrelated parent re-render does not repaint", () => {
    let bump: () => void = () => {};
    const onPick = vi.fn();
    function Parent() {
      const [n, setN] = useState(0);
      bump = () => setN((x) => x + 1);
      return (
        <div data-n={n}>
          <ImageCanvas {...baseProps({ onPick })} />
        </div>
      );
    }
    render(<Parent />);
    const before = { ...fake.calls };
    bump();
    bump();
    expect(fake.calls).toEqual(before);
  });

  it("PERF-03 changing the selection repaints only the overlay, not the mask fills", () => {
    const { rerender } = render(<ImageCanvas {...baseProps()} />);
    const fillsAtMount = fake.calls.fill ?? 0;
    rerender(<ImageCanvas {...baseProps({ showMasks: false, selectedId: "m1" })} />);
    rerender(<ImageCanvas {...baseProps({ showMasks: false, selectedId: "m0" })} />);
    expect(fake.calls.fill ?? 0).toBe(fillsAtMount); // hidden masks are cleared, never refilled
    expect(fake.calls.stroke ?? 0).toBeGreaterThan(masks.length); // outline strokes were drawn
  });

  it("PERF-03 showing the masks again repaints the mask layer once", () => {
    const { rerender } = render(<ImageCanvas {...baseProps({ showMasks: false, selectedId: "m1" })} />);
    const fills = fake.calls.fill ?? 0;
    rerender(<ImageCanvas {...baseProps({ showMasks: true })} />);
    expect((fake.calls.fill ?? 0) - fills).toBe(masks.length);
  });

  it("PERF-04 the backing store follows the displayed size, not the image size", () => {
    render(<ImageCanvas {...baseProps()} />);
    const layers = screen.getByTestId("canvas").querySelectorAll("canvas");
    expect(layers.length).toBe(3);
    for (const c of layers) {
      expect(c.width).toBe(400); // css 400x300 at dpr 1 (the image is 400x300 display px here)
      expect(c.height).toBe(300);
    }
  });

  it("CLS-24 the stage and its layers cannot be dragged natively", () => {
    render(<ImageCanvas {...baseProps()} />);
    const stage = screen.getByTestId("canvas");
    expect(stage).toHaveAttribute("draggable", "false");
    for (const c of stage.querySelectorAll("canvas")) expect(c).toHaveAttribute("draggable", "false");
    const ev = new Event("dragstart", { bubbles: true, cancelable: true });
    stage.dispatchEvent(ev);
    expect(ev.defaultPrevented).toBe(true);
    const sel = new Event("selectstart", { bubbles: true, cancelable: true });
    stage.dispatchEvent(sel);
    expect(sel.defaultPrevented).toBe(true);
  });

  it("CLS-24 classic mode has no pan/zoom: a drag never changes the view", () => {
    render(<ImageCanvas {...baseProps({ classic: true })} />);
    const stage = screen.getByTestId("canvas");
    fireEvent.pointerDown(stage, { clientX: 100, clientY: 100, button: 0 });
    fireEvent.pointerMove(stage, { clientX: 200, clientY: 150 });
    fireEvent.pointerUp(stage, { clientX: 200, clientY: 150, button: 0 });
    expect(stage).toHaveAttribute("data-zoom", "1");
    fireEvent.wheel(stage, { deltaY: -100, clientX: 100, clientY: 100 });
    expect(stage).toHaveAttribute("data-zoom", "1");
  });

  for (const classic of [true, false]) {
    it(`CLS-26 the selection outline is identical for a light and a dark mask fill (${classic ? "classic" : "modern"})`, () => {
      // colours are seeded by mask index: find one light and one dark fill
      const lum = (c: string) => {
        const [r, g, b] = [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
        return 0.299 * r! + 0.587 * g! + 0.114 * b!;
      };
      const ids = Array.from({ length: 40 }, (_, i) => `m${i}`).sort((a, b) => lum(maskColor(a)) - lum(maskColor(b)));
      const [dark, light] = [ids[0]!, ids[ids.length - 1]!];
      expect(lum(maskColor(light)) - lum(maskColor(dark))).toBeGreaterThan(80);
      const run = (id: string) => {
        const rec: [string, unknown][] = [];
        const ctx = fake.ctx as unknown as Record<string, unknown>;
        let ls: unknown;
        Object.defineProperty(ctx, "strokeStyle", { configurable: true, set: (v) => rec.push(["color", v]), get: () => ls });
        Object.defineProperty(ctx, "lineWidth", { configurable: true, set: (v) => rec.push(["width", v]), get: () => ls });
        const ms = [mask(id, 0, 0, 100)];
        render(<ImageCanvas {...baseProps({ masks: ms, showMasks: false, selectedId: id, classic })} />);
        return rec;
      };
      const a = run(dark);
      document.body.innerHTML = "";
      const b = run(light);
      expect(a.length).toBeGreaterThan(0);
      expect(b).toEqual(a);
      const colors = a.filter(([k]) => k === "color").map(([, v]) => v);
      expect(colors).toEqual(["#ff0000"]);
    });
  }

  it("CLS-26 stroke widths are CSS pixels: a drawing shown at half its display size gets 2x widths", () => {
    const rec: number[] = [];
    const ctx = fake.ctx as unknown as Record<string, unknown>;
    Object.defineProperty(ctx, "lineWidth", { configurable: true, set: (v) => rec.push(v as number), get: () => 0 });
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockReturnValue({
      left: 0, top: 0, width: 200, height: 150, right: 200, bottom: 150, x: 0, y: 0, toJSON: () => ({}),
    });
    render(<ImageCanvas {...baseProps({ showMasks: false, selectedId: "m0", classic: true })} />);
    expect(rec).toContain(4); // 2 CSS px = 4 display px at 400 display px shown in 200 CSS px
  });

  it("SEL-02 a click picks the mask under the pointer (display-size mapping)", () => {
    const onPick = vi.fn();
    render(<ImageCanvas {...baseProps({ onPick })} />);
    const stage = screen.getByTestId("canvas");
    fireEvent.pointerDown(stage, { clientX: 150, clientY: 150, button: 0 });
    fireEvent.pointerUp(stage, { clientX: 150, clientY: 150, button: 0 });
    expect(onPick).toHaveBeenCalledWith(["m0", "m1"]);
  });
});
