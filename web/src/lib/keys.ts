// Keyboard shortcut dispatch (KEY-01..04, IMP-10). Pure so it can be tested without a DOM.

export type KeyActionName =
  | "cycle"
  | "mergeSelect"
  | "subtract"
  | "redraw"
  | "next"
  | "previous"
  | "save";

/** Exactly the four shortcuts of the old app (KEY-04). */
export const CORE_KEYS: Record<string, KeyActionName> = {
  d: "cycle",
  m: "mergeSelect",
  s: "subtract",
  " ": "redraw",
};

/** Added shortcuts (IMP-10). */
export const NAV_KEYS: Record<string, KeyActionName> = {
  n: "next",
  p: "previous",
  Enter: "save",
};

export interface KeyTarget {
  tag: string;
  type: string | null;
  editable: boolean;
  role: string | null;
}

export interface KeyInfo {
  key: string;
  ctrlKey: boolean;
  metaKey: boolean;
  altKey: boolean;
  target: KeyTarget;
}

const BUTTON_INPUT_TYPES = new Set(["checkbox", "radio", "button", "submit", "reset"]);

function isTyping(t: KeyTarget): boolean {
  if (t.editable || t.tag === "textarea" || t.tag === "select") return true;
  return t.tag === "input" && !BUTTON_INPUT_TYPES.has(t.type ?? "text");
}

function isButtonLike(t: KeyTarget): boolean {
  return (
    t.tag === "button" ||
    t.role === "button" ||
    (t.tag === "input" && BUTTON_INPUT_TYPES.has(t.type ?? ""))
  );
}

export function keyAction(e: KeyInfo): KeyActionName | null {
  if (e.ctrlKey || e.metaKey || e.altKey) return null;
  if (isTyping(e.target)) return null;
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  const action = CORE_KEYS[k] ?? NAV_KEYS[k] ?? null;
  if (action === null) return null;
  // The browser already activates a focused button on Space/Enter (KEY-03).
  if (isButtonLike(e.target) && (k === " " || k === "Enter")) return null;
  return action;
}

export function keyInfoFromEvent(e: KeyboardEvent): KeyInfo {
  const el = e.target instanceof HTMLElement ? e.target : null;
  return {
    key: e.key,
    ctrlKey: e.ctrlKey,
    metaKey: e.metaKey,
    altKey: e.altKey,
    target: {
      tag: el?.tagName.toLowerCase() ?? "body",
      type: el instanceof HTMLInputElement ? el.type : null,
      editable: el?.isContentEditable ?? false,
      role: el?.getAttribute("role") ?? null,
    },
  };
}
