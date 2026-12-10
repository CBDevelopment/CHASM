// UI mode preference: query param > localStorage > classic (CLS-01..03, CLS-23), and the classic title (CLS-04).

export type UiMode = "modern" | "classic";
export const UI_STORAGE_KEY = "chasm-ui";

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

const isMode = (v: string | null | undefined): v is UiMode => v === "modern" || v === "classic";

/** `?ui=classic|modern` forces a mode (deterministic for tests); otherwise the stored one; else classic. */
export function parseUiMode(search: string, stored: string | null): UiMode {
  const q = new URLSearchParams(search).get("ui");
  if (isMode(q)) return q;
  return isMode(stored) ? stored : "classic";
}

export function readUiMode(search: string, storage: StorageLike | null): UiMode {
  let stored: string | null = null;
  try {
    stored = storage?.getItem(UI_STORAGE_KEY) ?? null;
  } catch {
    /* storage blocked: use the default */
  }
  return parseUiMode(search, stored);
}

export function storeUiMode(mode: UiMode, storage: StorageLike | null): void {
  try {
    storage?.setItem(UI_STORAGE_KEY, mode);
  } catch {
    /* storage blocked: the choice just does not persist */
  }
}

/** Classic mode has no status bar, so progress and the unsaved mark live in the tab title. */
export function classicTitle(s: {
  index: number | null;
  total: number;
  name: string | null;
  dirty: boolean;
}): string {
  const base = `CHASM - ${s.index === null ? 0 : s.index + 1} of ${s.total}`;
  return s.name ? `${base} ${s.name}${s.dirty ? " *" : ""}` : base;
}
