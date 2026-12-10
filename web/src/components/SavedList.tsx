"use client";

import { Thumb } from "./Thumb";
import { savedRowLabel, type AppState } from "@/lib/state";

export function SavedList({
  state,
  onDelete,
  onHighlight,
}: {
  state: AppState;
  onDelete: (index: number) => void;
  onHighlight: (index: number | null) => void;
}) {
  return (
    <section aria-label="Saved coronal holes">
      <h2 className="saved-title">Saved Coronal Holes</h2>
      <ul className="list saved" data-testid="saved-list">
        {state.annotations.map((a, i) => (
          <li
            key={`${a.mask.id}-${i}`}
            className={state.highlightId === a.mask.id ? "active" : ""}
            onClick={() => onHighlight(state.highlightId === a.mask.id ? null : i)}
          >
            <Thumb mask={a.mask} size={75} />
            <span className="label">{savedRowLabel(a)}</span>
            <button
              aria-label={`Delete saved coronal hole ${i + 1}`}
              onClick={(e) => {
                e.stopPropagation();
                onDelete(i);
              }}
            >
              -
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
