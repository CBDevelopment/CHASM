"use client";

import { SavedList } from "./SavedList";
import { ShortcutLegend } from "./ShortcutLegend";
import { digitsOnly } from "@/lib/validation";
import { infoText, type AppState, type FormState } from "@/lib/state";
import type { Confidence, Polarity } from "@/lib/types";

export function Controls({
  state,
  busy,
  onForm,
  onPrevious,
  onNext,
  onSave,
  onDelete,
  onHighlight,
}: {
  state: AppState;
  busy: boolean;
  onForm: (patch: Partial<FormState>) => void;
  onPrevious: () => void;
  onNext: () => void;
  onSave: () => void;
  onDelete: (index: number) => void;
  onHighlight: (index: number | null) => void;
}) {
  const f = state.form;
  return (
    <aside className="right" aria-label="Controls">
      <h2>Coronal Hole Masks</h2>
      <div className="row">
        <button onClick={onPrevious} disabled={busy || !state.drawing}>
          Previous Drawing
        </button>
        <button className="primary" onClick={onNext} disabled={busy}>
          Next Drawing
        </button>
      </div>
      <div className="row">
        <label>
          <input
            type="checkbox"
            checked={f.noCh}
            onChange={(e) => onForm({ noCh: e.target.checked })}
          />
          No Coronal Holes
        </label>
      </div>
      <div className="row">
        <label>
          True CHs
          <input
            type="text"
            inputMode="numeric"
            value={f.trueChs}
            onChange={(e) => digitsOnly(e.target.value) && onForm({ trueChs: e.target.value })}
          />
        </label>
        <label>
          Saved CHs
          <input type="text" readOnly value={state.annotations.length} data-testid="saved-count" />
        </label>
      </div>
      <div className="row">
        <label>
          ID
          <input
            type="text"
            inputMode="numeric"
            value={f.id}
            onChange={(e) => digitsOnly(e.target.value) && onForm({ id: e.target.value })}
          />
        </label>
        <label>
          Confidence
          <select value={f.confidence} onChange={(e) => onForm({ confidence: e.target.value as Confidence })}>
            {["1", "2", "3", "4"].map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
        </label>
        <label>
          Polarity
          <select value={f.polarity} onChange={(e) => onForm({ polarity: e.target.value as Polarity })}>
            <option>+</option>
            <option>-</option>
          </select>
        </label>
      </div>
      <div className="row">
        <label>
          <input type="checkbox" checked={f.flagged} onChange={(e) => onForm({ flagged: e.target.checked })} />
          Flag Bad
        </label>
      </div>
      <button className="primary" onClick={onSave} disabled={!state.drawing}>
        Save Coronal Hole
      </button>
      <div className="info" data-testid="info" aria-live="polite">
        {infoText(state)}
      </div>
      <SavedList state={state} onDelete={onDelete} onHighlight={onHighlight} />
      <ShortcutLegend />
    </aside>
  );
}
