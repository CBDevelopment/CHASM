"use client";

import { Thumb } from "./Thumb";
import { queueRows, subtractHint, type AppState } from "@/lib/state";

export function MergePanel({
  state,
  onSelect,
  onRemove,
  onMerge,
  onSubtract,
}: {
  state: AppState;
  onSelect: () => void;
  onRemove: (id: string) => void;
  onMerge: () => void;
  onSubtract: () => void;
}) {
  const rows = queueRows(state);
  const hint = subtractHint(state.queue);
  return (
    <section className="merge" aria-label="Merge masks" data-testid="merge-panel">
      <ul className="list queue" data-testid="merge-list">
        {rows.map((r) => {
          const mask = state.masks.find((m) => m.id === r.id);
          return (
            <li key={r.id} data-mask-id={r.id}>
              {mask && <Thumb mask={mask} size={50} />}
              <span className="label">
                {r.position}. {r.label}
              </span>
              <button aria-label={`Remove ${r.label}`} onClick={() => onRemove(r.id)}>
                -
              </button>
            </li>
          );
        })}
      </ul>
      {hint && <div className="info subtract-hint" data-testid="subtract-hint">Subtract: {hint}</div>}
      <div className="merge-buttons">
        <button onClick={onSelect}>Select for Merge</button>
        <button onClick={onMerge}>Merge Selected Masks</button>
        <button className="subtract-btn" onClick={onSubtract}>
          Subtract Selected Masks
        </button>
      </div>
    </section>
  );
}
