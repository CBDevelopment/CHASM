"use client";

import { useEffect, useRef } from "react";
import { thumbnailPolygon } from "@/lib/thumbnail";
import type { MaskPayload } from "@/lib/types";

export function Thumb({
  mask,
  size,
  width,
  height,
}: {
  mask: MaskPayload;
  size?: number;
  width?: number;
  height?: number;
}) {
  const w = width ?? size ?? 50;
  const h = height ?? size ?? 50;
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);
    const pts = thumbnailPolygon(mask, { w, h });
    if (pts.length === 0) return;
    const color = getComputedStyle(document.documentElement).getPropertyValue("--thumb").trim() || "#1976d2";
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.fill();
    ctx.stroke();
  }, [mask, w, h]);
  return <canvas ref={ref} width={w} height={h} aria-hidden="true" data-testid="thumb" />;
}
