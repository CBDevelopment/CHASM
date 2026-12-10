"use client";

import { useEffect } from "react";
import type { Notice } from "@/lib/state";

export function Toast({ notice, onDismiss }: { notice: Notice | null; onDismiss: () => void }) {
  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(onDismiss, notice.kind === "error" ? 6000 : 3500);
    return () => clearTimeout(t);
  }, [notice, onDismiss]);
  if (!notice) return null;
  return (
    <div className={`toast ${notice.kind}`} role={notice.kind === "error" ? "alert" : "status"} data-testid="toast">
      {notice.text}
    </div>
  );
}
