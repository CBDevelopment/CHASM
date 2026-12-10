import { describe, expect, it, vi } from "vitest";
import { ApiError, createApi } from "./api";

function fakeFetch(responder: (url: string, init?: RequestInit) => { status?: number; body: unknown }) {
  return vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
    const r = responder(String(url), init);
    return new Response(JSON.stringify(r.body), {
      status: r.status ?? 200,
      headers: { "content-type": "application/json" },
    });
  });
}

describe("api client", () => {
  it("NAV-01 next posts from=null and returns the drawing", async () => {
    const f = fakeFetch(() => ({ body: { drawing: { index: 0 } } }));
    const api = createApi({ fetch: f as unknown as typeof fetch });
    const r = await api.next(null);
    expect(r).toEqual({ drawing: { index: 0 } });
    expect(f).toHaveBeenCalledWith(
      "/api/session/next",
      expect.objectContaining({ method: "POST", body: JSON.stringify({ from: null }) }),
    );
  });

  it("base url override is prefixed to every call", async () => {
    const f = fakeFetch(() => ({ body: { total: 3, done: 0, config: { min_area: 1, max_area: 2 }, current: null } }));
    const api = createApi({ baseUrl: "http://127.0.0.1:9", fetch: f as unknown as typeof fetch });
    await api.session();
    expect(f.mock.calls[0]?.[0]).toBe("http://127.0.0.1:9/api/session");
  });

  it("NAV-07 previous posts the current index", async () => {
    const f = fakeFetch(() => ({ body: { drawing: { index: 0 } } }));
    await createApi({ fetch: f as unknown as typeof fetch }).previous(2);
    expect(f.mock.calls[0]?.[0]).toBe("/api/session/previous");
    expect(JSON.parse(String(f.mock.calls[0]?.[1]?.body))).toEqual({ from: 2 });
  });

  it("MRG-04/05 merge and subtract post ids", async () => {
    const f = fakeFetch(() => ({ body: { mask: { id: "d1" } } }));
    const api = createApi({ fetch: f as unknown as typeof fetch });
    await api.merge(4, ["m1", "m2"]);
    await api.subtract(4, ["m1", "m2"]);
    expect(f.mock.calls[0]?.[0]).toBe("/api/drawings/4/merge");
    expect(f.mock.calls[1]?.[0]).toBe("/api/drawings/4/subtract");
    expect(JSON.parse(String(f.mock.calls[1]?.[1]?.body))).toEqual({ ids: ["m1", "m2"] });
  });

  it("SAV save posts the request body", async () => {
    const f = fakeFetch(() => ({ body: { saved: true, npz: "a", json: "b", warnings: [] } }));
    const req = { annotations: [], true_chs: 0, no_ch: true, quality: "Good" as const, elapsed_seconds: 1 };
    const r = await createApi({ fetch: f as unknown as typeof fetch }).save(1, req);
    expect(r.saved).toBe(true);
    expect(f.mock.calls[0]?.[0]).toBe("/api/drawings/1/save");
    expect(JSON.parse(String(f.mock.calls[0]?.[1]?.body))).toEqual(req);
  });

  it("ERR-06 error envelope becomes ApiError with code and message", async () => {
    const f = fakeFetch(() => ({ status: 422, body: { error: { code: "empty_result", message: "Result is empty" } } }));
    const p = createApi({ fetch: f as unknown as typeof fetch }).merge(0, ["a", "b"]);
    await expect(p).rejects.toMatchObject({ name: "ApiError", status: 422, code: "empty_result", message: "Result is empty" });
    await p.catch((e) => expect(e).toBeInstanceOf(ApiError));
  });

  it("ERR-01 error envelope may carry the index of the unopenable drawing", async () => {
    const f = fakeFetch(() => ({
      status: 422,
      body: { error: { code: "no_mask_file", message: "No SAM masks for 2017-01-01", index: 3 } },
    }));
    const p = createApi({ fetch: f as unknown as typeof fetch }).next(2);
    await expect(p).rejects.toMatchObject({ code: "no_mask_file", index: 3 });
  });

  it("errors without an index leave it undefined", async () => {
    const f = fakeFetch(() => ({ status: 422, body: { error: { code: "empty_result", message: "x" } } }));
    await createApi({ fetch: f as unknown as typeof fetch })
      .merge(0, ["a", "b"])
      .catch((e: ApiError) => expect(e.index).toBeUndefined());
  });

  it("SAV-20 non-json server error still produces a readable message", async () => {
    const f = vi.fn(async () => new Response("boom", { status: 500 }));
    await expect(createApi({ fetch: f as unknown as typeof fetch }).session()).rejects.toMatchObject({
      status: 500,
      message: expect.stringContaining("500"),
    });
  });

  it("ERR-02 network failure becomes a friendly ApiError", async () => {
    const f = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    });
    await expect(createApi({ fetch: f as unknown as typeof fetch }).session()).rejects.toMatchObject({
      status: 0,
      code: "network",
    });
  });

  it("image url is built with the base url", () => {
    const api = createApi({ baseUrl: "http://x" });
    expect(api.url("/api/drawings/0/image")).toBe("http://x/api/drawings/0/image");
  });
});
