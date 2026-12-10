"use client";

import type { ReactNode } from "react";

export interface DialogAction {
  label: string;
  onClick: () => void;
  primary?: boolean;
}

export function ConfirmDialog({
  title,
  children,
  actions,
}: {
  title: string;
  children: ReactNode;
  actions: DialogAction[];
}) {
  return (
    <div className="overlay">
      <div className="dialog" role="dialog" aria-modal="true" aria-label={title}>
        <h2>{title}</h2>
        <div>{children}</div>
        <div className="actions">
          {actions.map((a) => (
            <button key={a.label} className={a.primary ? "primary" : ""} onClick={a.onClick}>
              {a.label}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
