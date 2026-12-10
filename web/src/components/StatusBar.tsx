import { progressText, saveStatus, saveStatusText, type AppState } from "@/lib/state";

const DOT_LABEL = {
  none: "not annotated yet",
  unsaved: "unsaved changes",
  saved: "all changes saved",
} as const;

export function StatusBar({ state }: { state: AppState }) {
  const status = saveStatus(state);
  return (
    <div className="status" data-testid="status">
      <span data-testid="progress">{progressText(state)}</span>
      <span className="name" data-testid="filename">
        {state.drawing?.name ?? "No drawing loaded"}
      </span>
      {state.drawing && <span>{state.drawing.date}</span>}
      <span style={{ marginLeft: "auto" }}>
        <span className={`dot ${status}`} role="img" aria-label={DOT_LABEL[status]} data-testid="save-dot" />
        <span data-testid="save-state">{saveStatusText(status)}</span>
      </span>
    </div>
  );
}
