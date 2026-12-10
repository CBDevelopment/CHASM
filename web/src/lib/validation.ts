import type { SavedAnnotation } from "./types";

export const digitsOnly = (s: string): boolean => /^\d*$/.test(s);

/** Warnings for a new annotation; never blocking (ANN-05, SAV-17). */
export function validateAnnotation(
  existing: readonly SavedAnnotation[],
  next: { maskId: string; id: string },
): string[] {
  const w: string[] = [];
  if (next.id === "") w.push("The ID is empty.");
  if (existing.some((a) => a.mask.id === next.maskId)) w.push("This mask is already saved.");
  if (next.id !== "" && existing.some((a) => a.id === next.id)) {
    w.push(`ID ${next.id} is already used by another saved coronal hole.`);
  }
  return w;
}

export type LeavePlan =
  | { kind: "save" }
  | { kind: "skip" }
  | { kind: "confirmSkip" }
  | { kind: "invalid"; message: string };

/** What Next/Previous must do with the current drawing (SAV-02, SAV-03, SAV-05). */
export function planLeave(
  s: { annotations: number; noCh: boolean; trueChs: string },
  direction: "next" | "previous",
): LeavePlan {
  if (s.noCh && s.annotations > 0) {
    return {
      kind: "invalid",
      message: "No Coronal Holes can only be checked when no coronal holes are saved.",
    };
  }
  if (s.annotations > 0) {
    if (s.trueChs === "") {
      return { kind: "invalid", message: "Enter the true number of coronal holes before continuing." };
    }
    return { kind: "save" };
  }
  if (s.noCh) return { kind: "save" };
  return direction === "next" ? { kind: "confirmSkip" } : { kind: "skip" };
}

export function mergeProblem(queue: readonly string[]): string | null {
  return queue.length >= 2 ? null : "Need at least two masks to merge.";
}

export function subtractProblem(queue: readonly string[]): string | null {
  return queue.length === 2 ? null : "Can only subtract two masks.";
}
