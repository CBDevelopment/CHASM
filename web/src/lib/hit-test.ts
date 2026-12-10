import type { MaskPayload, Point, Polygon } from "./types";

/** Tolerance in display pixels: a point this close to an edge still hits (SEL-02). */
const EDGE_TOLERANCE = 1;

function distToSegment(p: Point, a: Point, b: Point): number {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len2 = dx * dx + dy * dy;
  let t = len2 === 0 ? 0 : ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
}

/** Even-odd point-in-polygon with edge tolerance. */
export function pointInPolygon(p: Point, poly: Polygon): boolean {
  if (poly.length < 3) return false;
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i]!;
    const b = poly[j]!;
    if (distToSegment(p, a, b) <= EDGE_TOLERANCE) return true;
    if (a[1] > p[1] !== b[1] > p[1] && p[0] < ((b[0] - a[0]) * (p[1] - a[1])) / (b[1] - a[1]) + a[0]) {
      inside = !inside;
    }
  }
  return inside;
}

/**
 * Ids of every mask under the point, bottom-most first (array order is draw order).
 * A mask with several components yields a single candidate.
 */
export function candidatesAt(masks: readonly MaskPayload[], p: Point): string[] {
  const out: string[] = [];
  for (const m of masks) {
    if (m.polygons.some((poly) => pointInPolygon(p, poly))) out.push(m.id);
  }
  return out;
}

export interface RectLike {
  left: number;
  top: number;
  width: number;
  height: number;
}

/** Client (viewport) coordinates to canvas display pixels under CSS scaling (SCR-04). */
export function clientToDisplay(
  client: Point,
  rect: RectLike,
  canvas: { width: number; height: number },
): Point {
  return [
    ((client[0] - rect.left) * canvas.width) / rect.width,
    ((client[1] - rect.top) * canvas.height) / rect.height,
  ];
}

/** Display pixels to full-resolution pixels (RND-04). */
export function displayToFull(p: Point, scale: number): Point {
  const r = (v: number) => Math.round(v * 1e6) / 1e6;
  return [r(p[0] * scale), r(p[1] * scale)];
}

// ---- zoom / pan (IMP-07) ----

export interface View {
  zoom: number;
  tx: number;
  ty: number;
}

export const MAX_ZOOM = 8;
export const identityView = (): View => ({ zoom: 1, tx: 0, ty: 0 });

export function clampView(v: View, size?: { width: number; height: number }): View {
  if (!size) return v;
  const minX = size.width * (1 - v.zoom);
  const minY = size.height * (1 - v.zoom);
  return { ...v, tx: Math.min(0, Math.max(minX, v.tx)), ty: Math.min(0, Math.max(minY, v.ty)) };
}

/** Screen point (in unzoomed canvas space) to display pixel. */
export function viewToDisplay(v: View, s: Point): Point {
  return [(s[0] - v.tx) / v.zoom, (s[1] - v.ty) / v.zoom];
}

/** Multiply the zoom by `factor`, keeping the display point under `anchor` fixed. */
export function zoomAt(
  v: View,
  factor: number,
  anchor: Point,
  size?: { width: number; height: number },
): View {
  const zoom = Math.max(1, Math.min(MAX_ZOOM, v.zoom * factor));
  const [dx, dy] = viewToDisplay(v, anchor);
  return clampView({ zoom, tx: anchor[0] - dx * zoom, ty: anchor[1] - dy * zoom }, size);
}

export function panBy(
  v: View,
  dx: number,
  dy: number,
  size?: { width: number; height: number },
): View {
  return clampView({ ...v, tx: v.tx + dx, ty: v.ty + dy }, size);
}
