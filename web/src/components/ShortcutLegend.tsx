export function ShortcutLegend() {
  const rows: [string, string][] = [
    ["D", "cycle overlapping masks"],
    ["M", "select mask for merge"],
    ["S", "subtract the two queued masks"],
    ["Space", "show all masks again"],
    ["N / P", "next / previous drawing"],
    ["Enter", "save coronal hole"],
  ];
  return (
    <div className="legend" aria-label="Keyboard shortcuts" data-testid="legend">
      {rows.map(([k, d]) => (
        <span key={k} style={{ display: "contents" }}>
          <kbd>{k}</kbd>
          <span>{d}</span>
        </span>
      ))}
    </div>
  );
}
