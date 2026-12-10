import type {
  DrawingPayload,
  MaskPayload,
  NextResponse,
  SaveRequest,
  SaveResponse,
  SessionInfo,
} from "./types";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  /** Set when a specific drawing could not be opened; the caller may continue after it. */
  readonly index: number | undefined;
  constructor(status: number, code: string, message: string, index?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.index = index;
  }
}

export interface ApiOptions {
  /** Prefix for every request; empty means same origin (the normal `chasm gui` case). */
  baseUrl?: string;
  fetch?: typeof fetch;
}

export function createApi(opts: ApiOptions = {}) {
  const base = opts.baseUrl ?? "";
  const doFetch = opts.fetch ?? ((...a: Parameters<typeof fetch>) => fetch(...a));

  async function call<T>(path: string, body?: unknown): Promise<T> {
    let res: Response;
    try {
      res = await doFetch(
        `${base}${path}`,
        body === undefined
          ? { method: "GET" }
          : { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) },
      );
    } catch {
      throw new ApiError(0, "network", "Cannot reach the CHASM server. Is `chasm gui` still running?");
    }
    if (!res.ok) {
      let code = "http";
      let message = `Server error (${res.status})`;
      let index: number | undefined;
      try {
        const j = (await res.json()) as {
          error?: { code?: string; message?: string; index?: number };
        };
        if (j.error?.message) {
          code = j.error.code ?? code;
          message = j.error.message;
          index = typeof j.error.index === "number" ? j.error.index : undefined;
        }
      } catch {
        /* body was not JSON */
      }
      throw new ApiError(res.status, code, message, index);
    }
    return (await res.json()) as T;
  }

  return {
    url: (path: string) => `${base}${path}`,
    session: () => call<SessionInfo>("/api/session"),
    next: (from: number | null) => call<NextResponse>("/api/session/next", { from }),
    previous: (from: number) => call<{ drawing: DrawingPayload }>("/api/session/previous", { from }),
    drawing: (i: number) => call<{ drawing: DrawingPayload }>(`/api/drawings/${i}`),
    merge: (i: number, ids: string[]) => call<{ mask: MaskPayload }>(`/api/drawings/${i}/merge`, { ids }),
    subtract: (i: number, ids: string[]) =>
      call<{ mask: MaskPayload }>(`/api/drawings/${i}/subtract`, { ids }),
    save: (i: number, req: SaveRequest) => call<SaveResponse>(`/api/drawings/${i}/save`, req),
  };
}

export type Api = ReturnType<typeof createApi>;
