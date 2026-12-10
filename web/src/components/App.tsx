"use client";

import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { ClassicControls } from "./ClassicControls";
import { ConfirmDialog } from "./ConfirmDialog";
import { Controls } from "./Controls";
import { ImageCanvas } from "./ImageCanvas";
import { MergePanel } from "./MergePanel";
import { StatusBar } from "./StatusBar";
import { Toast } from "./Toast";
import { ApiError, type Api } from "@/lib/api";
import { keyAction, keyInfoFromEvent } from "@/lib/keys";
import { classicTitle, readUiMode, storeUiMode, type UiMode } from "@/lib/prefs";
import {
  createTimer,
  initialState,
  reduce,
  toSaveRequest,
  type AppState,
  type FormState,
} from "@/lib/state";
import { mergeProblem, planLeave, subtractProblem } from "@/lib/validation";

type Direction = "next" | "previous";
type Theme = "auto" | "light" | "dark";

export function App({ api }: { api: Api }) {
  const [state, dispatch] = useReducer(reduce, undefined, initialState);
  const [busy, setBusy] = useState(false);
  const [confirmSkip, setConfirmSkip] = useState<Direction | null>(null);
  const [theme, setTheme] = useState<Theme>("auto");
  // null until the preference is read on the client (the page is statically exported).
  const [uiMode, setUiMode] = useState<UiMode | null>(null);
  const timer = useRef(createTimer()).current;
  const stateRef = useRef(state);
  stateRef.current = state;

  const fail = useCallback((e: unknown) => {
    dispatch({ type: "notice", kind: "error", text: e instanceof ApiError ? e.message : String(e) });
  }, []);

  // Total drawing count for the "k of N" status (IMP-02).
  useEffect(() => {
    api.session().then((s) => dispatch({ type: "session", total: s.total }), fail);
  }, [api, fail]);

  // ---- loading the next/previous drawing ----
  const fetchDrawing = useCallback(
    async (direction: Direction) => {
      let from = stateRef.current.drawing?.index ?? null;
      const total = stateRef.current.total;
      for (;;) {
        try {
          if (direction === "next") {
            const r = await api.next(from);
            if ("finished" in r) {
              dispatch({ type: "finished" });
              return;
            }
            dispatch({ type: "loaded", drawing: r.drawing, total });
          } else if (from !== null) {
            const r = await api.previous(from);
            dispatch({ type: "loaded", drawing: r.drawing, total });
          }
          timer.start();
          return;
        } catch (e) {
          fail(e);
          // A drawing that cannot be opened is reported, then skipped (going forward only).
          const bad = e instanceof ApiError ? e.index : undefined;
          if (direction !== "next" || bad === undefined || bad === from) return;
          from = bad;
        }
      }
    },
    [api, fail, timer],
  );

  const saveCurrent = useCallback(
    async (s: AppState = stateRef.current): Promise<boolean> => {
    if (!s.drawing) return true;
    try {
      const res = await api.save(s.drawing.index, toSaveRequest(s, timer.seconds()));
      dispatch({ type: "saved" });
      for (const w of res.warnings) dispatch({ type: "notice", kind: "warn", text: w });
      return true;
    } catch (e) {
      fail(e);
      return false;
    }
  },
    [api, fail, timer],
  );

  const go = useCallback(
    async (direction: Direction, opts: { skipPrompt?: boolean; markNoCh?: boolean } = {}) => {
      const s = stateRef.current;
      setBusy(true);
      try {
        if (s.drawing && !s.finished) {
          if (opts.markNoCh) {
            dispatch({ type: "setForm", patch: { noCh: true } });
            const marked: AppState = {
              ...s,
              form: { ...s.form, noCh: true, trueChs: s.form.trueChs || "0" },
            };
            if (!(await saveCurrent(marked))) return;
          } else {
            const plan = planLeave(
              { annotations: s.annotations.length, noCh: s.form.noCh, trueChs: s.form.trueChs },
              direction,
            );
            if (plan.kind === "invalid") {
              dispatch({ type: "notice", kind: "error", text: plan.message });
              return;
            }
            if (plan.kind === "confirmSkip" && !opts.skipPrompt) {
              setConfirmSkip(direction);
              return;
            }
            if (plan.kind === "save" && !(await saveCurrent())) return;
          }
        }
        await fetchDrawing(direction);
      } finally {
        setBusy(false);
      }
    },
    [fetchDrawing, saveCurrent],
  );

  // ---- merge / subtract ----
  const derive = useCallback(
    async (kind: "merge" | "subtract") => {
      const s = stateRef.current;
      if (!s.drawing) return;
      const problem = kind === "merge" ? mergeProblem(s.queue) : subtractProblem(s.queue);
      if (problem) {
        dispatch({ type: "notice", kind: "error", text: problem });
        return;
      }
      try {
        const r =
          kind === "merge"
            ? await api.merge(s.drawing.index, s.queue)
            : await api.subtract(s.drawing.index, s.queue);
        dispatch({ type: "derived", mask: r.mask, removed: s.queue });
        dispatch({ type: "notice", kind: "info", text: kind === "merge" ? "Masks merged." : "Masks subtracted." });
      } catch (e) {
        fail(e);
      }
    },
    [api, fail],
  );

  // ---- keyboard ----
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (confirmSkip) return;
      const action = keyAction(keyInfoFromEvent(e));
      if (!action) return;
      e.preventDefault();
      switch (action) {
        case "cycle":
          return dispatch({ type: "cycle" });
        case "mergeSelect":
          return dispatch({ type: "mergeSelect" });
        case "redraw":
          return dispatch({ type: "redraw" });
        case "subtract":
          return void derive("subtract");
        case "next":
          return void go("next");
        case "previous":
          return void go("previous");
        case "save":
          return dispatch({ type: "addAnnotation" });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [confirmSkip, derive, go]);

  // ---- unsaved-leave prompt (KEY-07) and active-time timer (NAV-10) ----
  useEffect(() => {
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      if (stateRef.current.dirty) {
        e.preventDefault();
        e.returnValue = "";
      }
    };
    const onVisibility = () => (document.hidden ? timer.pause() : timer.resume());
    window.addEventListener("beforeunload", onBeforeUnload);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener("beforeunload", onBeforeUnload);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [timer]);

  // ---- classic / modern UI (switchable live, remembered, ?ui= forces one) ----
  useEffect(() => {
    setUiMode(readUiMode(window.location.search, safeStorage()));
  }, []);
  const switchUi = useCallback((mode: UiMode) => {
    setUiMode(mode);
    storeUiMode(mode, safeStorage());
  }, []);
  useEffect(() => {
    if (uiMode === null) return;
    document.documentElement.setAttribute("data-ui", uiMode);
  }, [uiMode]);
  useEffect(() => {
    if (uiMode === "classic") {
      document.title = classicTitle({
        index: state.drawing?.index ?? null,
        total: state.total,
        name: state.drawing?.name ?? null,
        dirty: state.dirty,
      });
    } else if (uiMode === "modern") {
      document.title = "Synoptic Map Viewer";
    }
  }, [uiMode, state.drawing, state.total, state.dirty]);

  // ---- theme ----
  useEffect(() => {
    const saved = localStorage.getItem("chasm-theme");
    if (saved === "light" || saved === "dark") setTheme(saved);
  }, []);
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "auto") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", theme);
    if (theme === "auto") localStorage.removeItem("chasm-theme");
    else localStorage.setItem("chasm-theme", theme);
  }, [theme]);

  const highlight =
    state.highlightId === null
      ? null
      : (state.annotations.find((a) => a.mask.id === state.highlightId)?.mask ?? null);

  if (uiMode === null) return null;
  const classic = uiMode === "classic";
  const dialog = confirmSkip && (
    <ConfirmDialog
      title="Nothing saved for this drawing"
      actions={[
        { label: "Cancel", onClick: () => setConfirmSkip(null) },
        {
          label: "Skip without saving",
          onClick: () => {
            const d = confirmSkip;
            setConfirmSkip(null);
            void go(d, { skipPrompt: true });
          },
        },
        {
          label: "Mark no coronal holes",
          primary: true,
          onClick: () => {
            const d = confirmSkip;
            setConfirmSkip(null);
            void go(d, { markNoCh: true });
          },
        },
      ]}
    >
      This drawing has no saved coronal holes. Skip it (it will be offered again later), or save it as
      having no coronal holes?
    </ConfirmDialog>
  );
  const common = (
    <>
      {state.drawing?.warnings.map((w) => (
        <div className="banner" key={w} role="note">
          {w}
        </div>
      ))}
      {state.finished && (
        <div className="done" data-testid="done" role="status">
          All drawings are annotated. Press Previous Drawing to review earlier ones.
        </div>
      )}
    </>
  );
  const canvasAndMerge = (
    <div className="left">
      <ImageCanvas
        drawing={state.drawing}
        imageUrl={state.drawing ? api.url(state.drawing.image_url) : null}
        masks={state.masks}
        showMasks={state.showMasks}
        selectedId={state.selectedId}
        highlight={highlight}
        classic={classic}
        onPick={(ids) => dispatch({ type: "click", ids })}
      />
      <MergePanel
        state={state}
        onSelect={() => dispatch({ type: "mergeSelect" })}
        onRemove={(id) => dispatch({ type: "removeQueued", id })}
        onMerge={() => void derive("merge")}
        onSubtract={() => void derive("subtract")}
      />
    </div>
  );
  const controlProps = {
    state,
    busy,
    onForm: (patch: Partial<FormState>) => dispatch({ type: "setForm", patch }),
    onPrevious: () => void go("previous"),
    onNext: () => void go("next"),
    onSave: () => dispatch({ type: "addAnnotation" }),
    onDelete: (index: number) => dispatch({ type: "deleteAnnotation", index }),
    onHighlight: (index: number | null) => dispatch({ type: "highlight", index }),
  };

  if (classic) {
    return (
      <div className="app classic" data-testid="app" data-ui="classic">
        {common}
        <div className="layout">
          {canvasAndMerge}
          <ClassicControls {...controlProps} />
        </div>
        <button className="ui-toggle" data-testid="ui-toggle" onClick={() => switchUi("modern")}>
          Switch to Modern UI
        </button>
        <Toast notice={state.notice} onDismiss={() => dispatch({ type: "clearNotice" })} />
        {dialog}
      </div>
    );
  }

  return (
    <div className="app" data-testid="app" data-ui="modern">
      <header className="header">
        <h1>Synoptic Map Viewer</h1>
        <button onClick={() => switchUi("classic")} data-testid="ui-toggle">
          Switch to Classic UI
        </button>
        <button
          onClick={() => setTheme((t) => (t === "auto" ? "dark" : t === "dark" ? "light" : "auto"))}
          aria-label="Toggle theme"
          data-testid="theme-toggle"
        >
          Theme: {theme}
        </button>
      </header>
      <StatusBar state={state} />
      {common}
      <div className="layout">
        {canvasAndMerge}
        <Controls {...controlProps} />
      </div>
      <Toast notice={state.notice} onDismiss={() => dispatch({ type: "clearNotice" })} />
      {dialog}
    </div>
  );
}

function safeStorage(): Storage | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}
