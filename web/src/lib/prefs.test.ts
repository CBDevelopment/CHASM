import { describe, expect, it } from "vitest";
import { UI_STORAGE_KEY, classicTitle, parseUiMode, readUiMode, storeUiMode } from "./prefs";

const memory = (init: Record<string, string> = {}) => {
  const data = { ...init };
  return {
    getItem: (k: string) => data[k] ?? null,
    setItem: (k: string, v: string) => void (data[k] = v),
    removeItem: (k: string) => void delete data[k],
    data,
  };
};

describe("ui mode preference", () => {
  it("CLS-01 query param wins over storage", () => {
    expect(parseUiMode("?ui=classic", "modern")).toBe("classic");
    expect(parseUiMode("?ui=modern", "classic")).toBe("modern");
    expect(parseUiMode("?x=1&ui=classic", null)).toBe("classic");
  });

  it("CLS-02 storage is used without a query; the default is classic", () => {
    expect(parseUiMode("", "modern")).toBe("modern");
    expect(parseUiMode("", "classic")).toBe("classic");
    expect(parseUiMode("", null)).toBe("classic");
    expect(parseUiMode("", "bogus")).toBe("classic");
  });

  it("CLS-02 an invalid query value is ignored", () => {
    expect(parseUiMode("?ui=fancy", "modern")).toBe("modern");
    expect(parseUiMode("?ui=", null)).toBe("classic");
  });

  it("CLS-23 nothing stored and no query gives classic", () => {
    expect(readUiMode("", memory())).toBe("classic");
    expect(readUiMode("", null)).toBe("classic");
  });

  it("CLS-03 persistence round trip", () => {
    const s = memory();
    storeUiMode("classic", s);
    expect(s.data[UI_STORAGE_KEY]).toBe("classic");
    expect(readUiMode("", s)).toBe("classic");
    storeUiMode("modern", s);
    expect(readUiMode("", s)).toBe("modern");
  });

  it("CLS-03 a forced query does not overwrite the stored preference", () => {
    const s = memory({ [UI_STORAGE_KEY]: "classic" });
    expect(readUiMode("?ui=modern", s)).toBe("modern");
    expect(s.data[UI_STORAGE_KEY]).toBe("classic");
    const m = memory({ [UI_STORAGE_KEY]: "modern" });
    expect(readUiMode("?ui=classic", m)).toBe("classic");
    expect(m.data[UI_STORAGE_KEY]).toBe("modern");
  });

  it("CLS-03 unavailable storage falls back to the default", () => {
    const broken = {
      getItem: () => {
        throw new Error("denied");
      },
      setItem: () => {
        throw new Error("denied");
      },
      removeItem: () => {},
    };
    expect(readUiMode("", broken)).toBe("classic");
    expect(() => storeUiMode("classic", broken)).not.toThrow();
  });
});

describe("classicTitle", () => {
  const name = "boul_neutl_fd_20190101_0625.jpg";
  it("CLS-04 shows k of N and the file name", () => {
    expect(classicTitle({ index: 2, total: 1448, name, dirty: false })).toBe(`CHASM - 3 of 1448 ${name}`);
  });
  it("CLS-04 marks unsaved changes", () => {
    expect(classicTitle({ index: 0, total: 3, name, dirty: true })).toBe(`CHASM - 1 of 3 ${name} *`);
  });
  it("CLS-04 before a drawing is loaded", () => {
    expect(classicTitle({ index: null, total: 3, name: null, dirty: false })).toBe("CHASM - 0 of 3");
  });
});
