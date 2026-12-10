export interface Size {
  w: number;
  h: number;
}

/** Default cap on backing-store pixels per layer (~4 MP: a 2x display of a 1000x500 CSS canvas). */
export const MAX_BACKING_PIXELS = 4_000_000;

/**
 * Backing-store size for a canvas layer shown at `css` size: css x devicePixelRatio, keeping the CSS aspect
 * ratio, capped in total pixels and NOT limited by the image size (the mask and outline layers are vector
 * strokes that stay crisp when a small image is shown large). Sizing to the display instead of to the
 * (up to 1600 px) image keeps every repaint proportional to what is on screen.
 */
export function backingSize(css: Size, dpr: number, _image: Size, maxPixels = MAX_BACKING_PIXELS): Size {
  if (css.w <= 0 || css.h <= 0) return { w: 1, h: 1 };
  const aspect = css.h / css.w;
  let w = css.w * Math.max(dpr, 0.1);
  const capped = w * w * aspect > maxPixels;
  if (capped) w = Math.sqrt(maxPixels / aspect);
  w = Math.max(1, capped ? Math.floor(w) : Math.round(w));
  return { w, h: Math.max(1, capped ? Math.floor(w * aspect) : Math.round(w * aspect)) };
}
