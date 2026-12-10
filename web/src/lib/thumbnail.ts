import type { MaskPayload, Point, Polygon } from "./types";

function polygonArea(poly: Polygon): number {
  let a = 0;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    a += poly[j]![0] * poly[i]![1] - poly[i]![0] * poly[j]![1];
  }
  return Math.abs(a) / 2;
}

/**
 * Thumbnail of a mask: its largest external contour scaled uniformly to fit a
 * `box` x `box` square, centred, integer-truncated (THM-01). Empty when there is
 * nothing to draw (THM-02).
 */
export function thumbnailPolygon(mask: MaskPayload, box: number | { w: number; h: number }): Point[] {
  const bw = typeof box === "number" ? box : box.w;
  const bh = typeof box === "number" ? box : box.h;
  let best: Polygon | null = null;
  let bestArea = -1;
  for (const poly of mask.polygons) {
    if (poly.length < 3) continue;
    const a = polygonArea(poly);
    if (a > bestArea) {
      best = poly;
      bestArea = a;
    }
  }
  if (!best) return [];
  const xs = best.map((p) => p[0]);
  const ys = best.map((p) => p[1]);
  const minX = Math.min(...xs);
  const minY = Math.min(...ys);
  const w = Math.max(...xs) - minX;
  const h = Math.max(...ys) - minY;
  if (w <= 0 && h <= 0) return [];
  const scale = Math.min(bw / (w || 1e-9), bh / (h || 1e-9));
  const ox = (bw - w * scale) / 2;
  const oy = (bh - h * scale) / 2;
  return best.map(
    (p): Point => [Math.trunc((p[0] - minX) * scale + ox), Math.trunc((p[1] - minY) * scale + oy)],
  );
}
