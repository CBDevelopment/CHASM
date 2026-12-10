// Pure UI state machine for the annotation screen. Server owns pixels; this owns
// selection, merge queue, the form and the saved list (see docs/gui-api-contract.md).

import type {
  Confidence,
  DrawingPayload,
  MaskPayload,
  Polarity,
  SaveRequest,
  SavedAnnotation,
} from "./types";
import { validateAnnotation } from "./validation";

export interface FormState {
  noCh: boolean;
  trueChs: string;
  id: string;
  confidence: Confidence;
  polarity: Polarity;
  flagged: boolean;
}

export interface Notice {
  kind: "info" | "warn" | "error";
  text: string;
  seq: number;
}

export interface AppState {
  total: number;
  finished: boolean;
  drawing: DrawingPayload | null;
  masks: MaskPayload[];
  showMasks: boolean;
  clicked: boolean;
  candidates: string[];
  candidateIdx: number;
  selectedId: string | null;
  highlightId: string | null;
  queue: string[];
  annotations: SavedAnnotation[];
  form: FormState;
  /** Unsaved edits (pending annotations or form changes). */
  dirty: boolean;
  /** A saved annotation file exists for this drawing (loaded with one, or saved this session). */
  saved: boolean;
  notice: Notice | null;
  noticeSeq: number;
}

export type Action =
  | { type: "loaded"; drawing: DrawingPayload; total: number }
  | { type: "session"; total: number }
  | { type: "finished" }
  | { type: "click"; ids: string[] }
  | { type: "cycle" }
  | { type: "redraw" }
  | { type: "mergeSelect" }
  | { type: "removeQueued"; id: string }
  | { type: "derived"; mask: MaskPayload; removed: string[] }
  | { type: "addAnnotation" }
  | { type: "deleteAnnotation"; index: number }
  | { type: "setForm"; patch: Partial<FormState> }
  | { type: "saved" }
  | { type: "highlight"; index: number | null }
  | { type: "notice"; kind: Notice["kind"]; text: string }
  | { type: "clearNotice" };

export const defaultForm = (): FormState => ({
  noCh: false,
  trueChs: "",
  id: "",
  confidence: "3",
  polarity: "+",
  flagged: false,
});

export const initialState = (): AppState => ({
  total: 0,
  finished: false,
  drawing: null,
  masks: [],
  showMasks: true,
  clicked: false,
  candidates: [],
  candidateIdx: 0,
  selectedId: null,
  highlightId: null,
  queue: [],
  annotations: [],
  form: defaultForm(),
  dirty: false,
  saved: false,
  notice: null,
  noticeSeq: 0,
});

/** Mask label: SAM masks by their original index, derived masks by id. */
export function maskLabel(id: string): string {
  return id.startsWith("m") ? `Mask ${id.slice(1)}` : `Mask ${id}`;
}

export function infoText(s: AppState): string {
  if (s.selectedId) {
    const m = s.masks.find((x) => x.id === s.selectedId);
    return `${maskLabel(s.selectedId)} selected: Area=${m?.area ?? 0}`;
  }
  return s.clicked ? "None" : "Click on a mask to select it.";
}

export function progressText(s: AppState): string {
  return `${s.drawing ? s.drawing.index + 1 : 0} of ${s.total}`;
}

export type SaveStatus = "none" | "unsaved" | "saved";

/** Not annotated yet, pending edits, or saved with nothing pending. */
export function saveStatus(s: AppState): SaveStatus {
  if (s.dirty) return "unsaved";
  return s.saved ? "saved" : "none";
}

export function saveStatusText(status: SaveStatus): string {
  return status === "none" ? "Not annotated yet" : status === "unsaved" ? "Unsaved changes" : "Saved";
}

export function savedRowLabel(a: SavedAnnotation): string {
  return `ID: ${a.id}, Polarity: ${a.polarity}, Confidence: ${a.confidence}, Flagged Bad: ${
    a.flagged ? "True" : "False"
  }`;
}

export interface QueueRow {
  id: string;
  position: number;
  label: string;
}

export function queueRows(s: AppState): QueueRow[] {
  return s.queue.map((id, i) => ({ id, position: i + 1, label: `${maskLabel(id)} selected to merge.` }));
}

export function subtractHint(queue: readonly string[]): string {
  return queue.length === 2 ? `${maskLabel(queue[0]!)} minus ${maskLabel(queue[1]!)}` : "";
}

const cleared = {
  showMasks: true,
  clicked: false,
  candidates: [] as string[],
  candidateIdx: 0,
  selectedId: null as string | null,
  highlightId: null as string | null,
};

function withNotice(s: AppState, kind: Notice["kind"], text: string): AppState {
  const seq = s.noticeSeq + 1;
  return { ...s, noticeSeq: seq, notice: { kind, text, seq } };
}

export function reduce(s: AppState, a: Action): AppState {
  switch (a.type) {
    case "loaded": {
      const ex = a.drawing.existing;
      return {
        ...initialState(),
        noticeSeq: s.noticeSeq,
        notice: s.notice,
        total: a.total,
        drawing: a.drawing,
        masks: a.drawing.masks,
        annotations: ex ? ex.annotations : [],
        saved: ex !== null,
        form: {
          ...defaultForm(),
          trueChs: ex ? String(ex.true_chs) : "",
          noCh: ex ? ex.annotations.length === 0 : false,
        },
      };
    }
    case "session":
      return { ...s, total: a.total };
    case "finished":
      return { ...s, finished: true, ...cleared, queue: [] };
    case "click":
      return {
        ...s,
        showMasks: false,
        clicked: true,
        candidates: a.ids,
        candidateIdx: 0,
        selectedId: a.ids[0] ?? null,
        highlightId: null,
      };
    case "cycle": {
      if (!s.clicked || s.candidates.length === 0) return s;
      const idx = (s.candidateIdx + 1) % s.candidates.length;
      return { ...s, candidateIdx: idx, selectedId: s.candidates[idx] ?? null };
    }
    case "redraw":
      return { ...s, ...cleared };
    case "mergeSelect": {
      const id = s.candidates[s.candidateIdx];
      if (id === undefined || s.queue.includes(id)) return s;
      return { ...s, queue: [...s.queue, id] };
    }
    case "removeQueued":
      return { ...s, queue: s.queue.filter((q) => q !== a.id) };
    case "derived":
      return {
        ...s,
        ...cleared,
        masks: [...s.masks.filter((m) => !a.removed.includes(m.id)), a.mask],
        queue: [],
      };
    case "addAnnotation": {
      const mask = s.masks.find((m) => m.id === s.selectedId);
      if (!s.selectedId || !mask) return withNotice(s, "error", "No mask selected");
      const warnings = validateAnnotation(s.annotations, { maskId: mask.id, id: s.form.id });
      const next: AppState = {
        ...s,
        dirty: true,
        annotations: [
          ...s.annotations,
          {
            mask,
            id: s.form.id,
            confidence: s.form.confidence,
            polarity: s.form.polarity,
            flagged: s.form.flagged,
          },
        ],
      };
      return warnings.length > 0
        ? withNotice(next, "warn", `Saved with warning: ${warnings.join(" ")}`)
        : withNotice(next, "info", "Coronal hole saved.");
    }
    case "deleteAnnotation": {
      const annotations = s.annotations.filter((_, i) => i !== a.index);
      const next = { ...s, annotations, dirty: true };
      return withNotice(
        annotations.some((x) => x.mask.id === s.highlightId) ? next : { ...next, highlightId: null },
        "info",
        "Coronal hole removed.",
      );
    }
    case "setForm": {
      const patch = { ...a.patch };
      if (patch.noCh === true && (patch.trueChs ?? s.form.trueChs) === "") patch.trueChs = "0";
      const touchesData = "noCh" in patch || "trueChs" in patch;
      return { ...s, form: { ...s.form, ...patch }, dirty: s.dirty || touchesData };
    }
    case "saved":
      return withNotice({ ...s, dirty: false, saved: true }, "info", "Drawing saved.");
    case "highlight":
      return { ...s, highlightId: a.index === null ? null : (s.annotations[a.index]?.mask.id ?? null) };
    case "notice":
      return withNotice(s, a.kind, a.text);
    case "clearNotice":
      return { ...s, notice: null };
  }
}

/** Quality as the old tool derived it: bad when any saved hole was flagged. */
export function toSaveRequest(s: AppState, elapsedSeconds: number): SaveRequest {
  return {
    annotations: s.annotations.map((a) => ({
      mask_id: a.mask.id,
      confidence: a.confidence,
      id: a.id,
      polarity: a.polarity,
      flagged: a.flagged,
    })),
    true_chs: s.form.trueChs === "" ? 0 : Number.parseInt(s.form.trueChs, 10),
    no_ch: s.form.noCh,
    quality: s.annotations.some((a) => a.flagged) ? "Bad" : "Good",
    elapsed_seconds: elapsedSeconds,
  };
}

/** Active-time stopwatch; the page pauses it when the tab is hidden (NAV-10). */
export function createTimer(now: () => number = () => performance.now()) {
  let acc = 0;
  let startedAt: number | null = null;
  return {
    start() {
      acc = 0;
      startedAt = now();
    },
    pause() {
      if (startedAt !== null) {
        acc += now() - startedAt;
        startedAt = null;
      }
    },
    resume() {
      if (startedAt === null) startedAt = now();
    },
    seconds(): number {
      return (acc + (startedAt === null ? 0 : now() - startedAt)) / 1000;
    },
  };
}
