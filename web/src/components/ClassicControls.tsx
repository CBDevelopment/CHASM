"use client";

import { useId } from "react";
import { SavedList } from "./SavedList";
import { Thumb } from "./Thumb";
import { digitsOnly } from "@/lib/validation";
import { infoText, type AppState, type FormState } from "@/lib/state";
import type { Confidence, Polarity } from "@/lib/types";

/** The right-hand column laid out like the original Tkinter window (CHASM paper, Fig. 3). */
export function ClassicControls({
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
  const uid = useId();
  const selected = state.masks.find((m) => m.id === state.selectedId);
  return (
    <aside className="right" aria-label="Controls">
      <h2 className="c-title">Coronal Hole Masks</h2>
      <div className="c-nav">
        <button className="c-nav-btn" onClick={onPrevious} disabled={busy || !state.drawing}>
          Previous Drawing
        </button>
        <button className="c-nav-btn" onClick={onNext} disabled={busy}>
          Next Drawing
        </button>
        <label className="c-check">
          <input type="checkbox" checked={f.noCh} onChange={(e) => onForm({ noCh: e.target.checked })} />
          No Coronal Holes
        </label>
      </div>
      <div className="c-form">
        <div className="c-thumb" data-testid="selected-thumb">
          {selected && <Thumb mask={selected} width={70} height={50} />}
        </div>
        <div className="c-fields">
          <label htmlFor={`${uid}-true`}>True CHs:</label>
          <input
            id={`${uid}-true`}
            className="c-entry"
            type="text"
            value={f.trueChs}
            onChange={(e) => digitsOnly(e.target.value) && onForm({ trueChs: e.target.value })}
          />
          <label htmlFor={`${uid}-saved`}>Saved CHs:</label>
          <input
            id={`${uid}-saved`}
            className="c-entry"
            type="text"
            readOnly
            value={state.annotations.length}
            data-testid="saved-count"
          />
          <label htmlFor={`${uid}-id`} className="c-id-label">
            ID:
          </label>
          <input
            id={`${uid}-id`}
            className="c-entry"
            type="text"
            value={f.id}
            onChange={(e) => digitsOnly(e.target.value) && onForm({ id: e.target.value })}
          />
          <label htmlFor={`${uid}-conf`}>Confidence:</label>
          <select
            id={`${uid}-conf`}
            className="c-combo"
            value={f.confidence}
            onChange={(e) => onForm({ confidence: e.target.value as Confidence })}
          >
            {["1", "2", "3", "4"].map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
          <label htmlFor={`${uid}-pol`} className="c-pol-label">
            Polarity:
          </label>
          <select
            id={`${uid}-pol`}
            className="c-combo"
            value={f.polarity}
            onChange={(e) => onForm({ polarity: e.target.value as Polarity })}
          >
            <option>+</option>
            <option>-</option>
          </select>
          <label className="c-check c-flag">
            <input type="checkbox" checked={f.flagged} onChange={(e) => onForm({ flagged: e.target.checked })} />
            Flag Bad
          </label>
        </div>
      </div>
      <button className="c-save" onClick={onSave} disabled={!state.drawing}>
        Save Coronal Hole
      </button>
      {/* The old label was never shown; keep it for screen readers only. */}
      <div className="sr-only" data-testid="info" aria-live="polite">
        {infoText(state)}
      </div>
      <div className="c-saved">
        <SavedList state={state} onDelete={onDelete} onHighlight={onHighlight} />
      </div>
    </aside>
  );
}
