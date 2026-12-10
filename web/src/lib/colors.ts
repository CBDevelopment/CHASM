// Stable mask colours (SEL-10) and the high-contrast selection outline (IMP-05).

function hslToHex(h: number, s: number, l: number): string {
  const a = s * Math.min(l, 1 - l);
  const f = (n: number) => {
    const k = (n + h / 30) % 12;
    const c = l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1));
    return Math.round(255 * c)
      .toString(16)
      .padStart(2, "0");
  };
  return `#${f(0)}${f(8)}${f(4)}`;
}

/** Deterministic colour for a mask index; golden-angle hue spacing keeps neighbours apart. */
export function colorForIndex(index: number): string {
  const hue = (index * 137.508) % 360;
  const sat = 0.55 + 0.3 * ((index * 0.618) % 1);
  const light = 0.42 + 0.2 * ((index * 0.382) % 1);
  return hslToHex(hue, sat, light);
}

/** `m<n>` masks use their SAM index, derived `d<n>` masks a separate range. */
export function maskColor(id: string): string {
  const n = Number.parseInt(id.slice(1), 10);
  if (Number.isNaN(n)) return colorForIndex(0);
  return id.startsWith("d") ? colorForIndex(10_000 + n) : colorForIndex(n);
}

/** Fill alpha of every mask, in both UI modes (user decision; the drawing stays readable through the fills). */
export const MASK_FILL_ALPHA = 0.5;

/** The selection outline: one plain red 2 CSS px line, the same for every mask whatever its fill (as in the old Tk app). */
export const SELECTION_OUTLINE = { color: "#ff0000", width: 2 } as const;
