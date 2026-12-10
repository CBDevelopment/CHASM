"use client";

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { backingSize, type Size } from "@/lib/canvas-size";
import { MASK_FILL_ALPHA, maskColor, SELECTION_OUTLINE } from "@/lib/colors";
import {
  candidatesAt,
  clientToDisplay,
  identityView,
  panBy,
  viewToDisplay,
  zoomAt,
  type View,
} from "@/lib/hit-test";
import type { DrawingPayload, MaskPayload, Polygon } from "@/lib/types";

function tracePolygons(ctx: CanvasRenderingContext2D, polygons: Polygon[]) {
  ctx.beginPath();
  for (const poly of polygons) {
    poly.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.closePath();
  }
}

export interface ImageCanvasProps {
  drawing: DrawingPayload | null;
  imageUrl: string | null;
  masks: MaskPayload[];
  showMasks: boolean;
  selectedId: string | null;
  highlight: MaskPayload | null;
  /** Classic mode: no zoom controls or wheel zoom, canvas fills its column. */
  classic?: boolean;
  onPick: (ids: string[]) => void;
}

const DRAG_THRESHOLD = 5;

export function ImageCanvas(p: ImageCanvasProps) {
  const stageRef = useRef<HTMLDivElement>(null);
  const baseRef = useRef<HTMLCanvasElement>(null);
  const maskRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  const [view, setView] = useState<View>(identityView());
  const [backing, setBacking] = useState<(Size & { cssW: number }) | null>(null);
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const size = p.drawing ? { width: p.drawing.display_width, height: p.drawing.display_height } : null;
  const sw = size?.width ?? 0;
  const sh = size?.height ?? 0;

  // Load the display image whenever the drawing changes; reset zoom.
  useEffect(() => {
    setView((v) => (v.zoom === 1 && v.tx === 0 && v.ty === 0 ? v : identityView()));
    if (!p.imageUrl) {
      setImg(null);
      return;
    }
    let cancelled = false;
    const el = new Image();
    el.onload = () => !cancelled && setImg(el);
    el.src = p.imageUrl;
    return () => {
      cancelled = true;
    };
  }, [p.imageUrl]);

  // Backing stores follow the displayed size x devicePixelRatio (not the image size).
  useLayoutEffect(() => {
    const stage = stageRef.current;
    if (!stage || !sw || !sh) return;
    const measure = () => {
      const r = stage.getBoundingClientRect();
      const s = backingSize({ w: r.width, h: r.height }, window.devicePixelRatio || 1, { w: sw, h: sh });
      const b = { ...s, cssW: r.width };
      setBacking((old) => (old && old.w === b.w && old.h === b.h && old.cssW === b.cssW ? old : b));
    };
    measure();
    const ro = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(measure);
    ro?.observe(stage);
    window.addEventListener("resize", measure);
    return () => {
      ro?.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [sw, sh]);

  /** Prepare a layer: clear it and map display coordinates (with the zoom/pan view) onto it. */
  const prepare = useCallback(
    (ref: React.RefObject<HTMLCanvasElement | null>): { ctx: CanvasRenderingContext2D; px: (cssPx: number) => number } | null => {
      const canvas = ref.current;
      const ctx = canvas?.getContext("2d");
      if (!canvas || !ctx || !backing || !sw) return null;
      const k = backing.w / sw;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, backing.w, backing.h);
      ctx.setTransform(k * view.zoom, 0, 0, k * view.zoom, k * view.tx, k * view.ty);
      ctx.lineJoin = "round";
      // line widths are given in CSS pixels, so strokes look the same size whatever the drawing's size, dpr or zoom
      return { ctx, px: (cssPx) => (cssPx * sw) / backing.cssW / view.zoom };
    },
    [backing, sw, view],
  );

  // Layer 1: the drawing image. Repainted only when the image, size or view changes.
  useEffect(() => {
    const l = prepare(baseRef);
    if (l && img) l.ctx.drawImage(img, 0, 0, sw, sh);
  }, [prepare, img, sw, sh]);

  // Layer 2: all mask fills. Selection changes do not touch it unless the masks are shown.
  useEffect(() => {
    const l = prepare(maskRef);
    if (!l || !p.showMasks) return;
    const { ctx, px } = l;
    for (const m of p.masks) {
      const color = maskColor(m.id);
      tracePolygons(ctx, m.polygons);
      ctx.globalAlpha = MASK_FILL_ALPHA;
      ctx.fillStyle = color;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = color;
      ctx.lineWidth = px(1);
      ctx.stroke();
    }
  }, [prepare, p.masks, p.showMasks]);

  // Layer 3: the selection outline and the merge-queue highlight (a few polygons).
  useEffect(() => {
    const l = prepare(overlayRef);
    if (!l) return;
    const { ctx, px } = l;
    if (!p.showMasks) {
      const sel = p.masks.find((m) => m.id === p.selectedId);
      if (sel) {
        tracePolygons(ctx, sel.polygons);
        ctx.strokeStyle = SELECTION_OUTLINE.color;
        ctx.lineWidth = px(SELECTION_OUTLINE.width);
        ctx.stroke();
      }
    }
    if (p.highlight) {
      tracePolygons(ctx, p.highlight.polygons);
      ctx.setLineDash([px(8), px(5)]);
      ctx.strokeStyle = "#00e5ff";
      ctx.lineWidth = px(3);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }, [prepare, p.masks, p.showMasks, p.selectedId, p.highlight]);

  const toDisplay = useCallback(
    (clientX: number, clientY: number) => {
      const stage = stageRef.current;
      if (!stage || !sw) return null;
      const s = clientToDisplay([clientX, clientY], stage.getBoundingClientRect(), { width: sw, height: sh });
      return { screen: s, display: viewToDisplay(view, s) };
    },
    [view, sw, sh],
  );

  // Native drags and text selection never start on the stage (a drag ghost would trail the pointer).
  // Wheel zoom needs a non-passive listener so the page does not scroll; classic has no zoom.
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage || !sw) return;
    const stop = (e: Event) => e.preventDefault();
    stage.addEventListener("dragstart", stop);
    stage.addEventListener("selectstart", stop);
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const pt = clientToDisplay([e.clientX, e.clientY], stage.getBoundingClientRect(), { width: sw, height: sh });
      setView((v) => zoomAt(v, e.deltaY < 0 ? 1.25 : 0.8, pt, { width: sw, height: sh }));
    };
    if (!p.classic) stage.addEventListener("wheel", onWheel, { passive: false });
    return () => {
      stage.removeEventListener("dragstart", stop);
      stage.removeEventListener("selectstart", stop);
      stage.removeEventListener("wheel", onWheel);
    };
  }, [sw, sh, p.classic]);

  if (!p.drawing || !size) {
    return (
      <div className="canvas-wrap">
        <div className="canvas-empty" data-testid="canvas-empty">
          Press Next Drawing to start.
        </div>
      </div>
    );
  }

  const zoomBy = (f: number) =>
    setView((v) => zoomAt(v, f, [size.width / 2, size.height / 2], size));
  const layerProps = { draggable: false, "aria-hidden": true, className: "canvas-layer" } as const;

  return (
    <div className="canvas-wrap">
      <div
        ref={stageRef}
        className="canvas-stage"
        data-testid="canvas"
        data-show-masks={p.showMasks}
        data-selected={p.selectedId ?? ""}
        data-zoom={view.zoom}
        role="img"
        aria-label="Synoptic map"
        draggable={false}
        // Exact aspect ratio (no letterboxing) so client -> display mapping stays linear.
        style={{
          aspectRatio: `${size.width} / ${size.height}`,
          width: p.classic ? "100%" : `min(100%, calc(72vh * ${size.width / size.height}))`,
        }}
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          drag.current = { x: e.clientX, y: e.clientY, moved: false };
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (!d) return;
          const dist = Math.hypot(e.clientX - d.x, e.clientY - d.y);
          if (!d.moved && dist < DRAG_THRESHOLD) return;
          d.moved = true;
          if (view.zoom > 1) {
            const k = size.width / stageRef.current!.getBoundingClientRect().width;
            setView((v) => panBy(v, (e.clientX - d.x) * k, (e.clientY - d.y) * k, size));
            d.x = e.clientX;
            d.y = e.clientY;
          }
        }}
        onPointerUp={(e) => {
          const d = drag.current;
          drag.current = null;
          if (!d || d.moved || e.button !== 0) return;
          const pt = toDisplay(e.clientX, e.clientY);
          if (pt) p.onPick(candidatesAt(p.masks, pt.display));
        }}
        onPointerLeave={() => {
          drag.current = null;
        }}
        onDragStart={(e) => e.preventDefault()}
        onContextMenu={(e) => e.preventDefault()}
      >
        {(["base", "mask", "overlay"] as const).map((n) => (
          <canvas
            key={n}
            ref={n === "base" ? baseRef : n === "mask" ? maskRef : overlayRef}
            width={backing?.w ?? 1}
            height={backing?.h ?? 1}
            {...layerProps}
          />
        ))}
      </div>
      {!p.classic && (
      <div className="canvas-tools" role="group" aria-label="Zoom">
        <button aria-label="Zoom in" onClick={() => zoomBy(1.5)}>+</button>
        <button aria-label="Zoom out" onClick={() => zoomBy(1 / 1.5)}>-</button>
        <button aria-label="Reset zoom" onClick={() => setView(identityView())}>1×</button>
      </div>
      )}
    </div>
  );
}
