import { describe, expect, it } from "vitest";
import { InputError, parseCsv, parseInput } from "./parse";

describe("parseInput", () => {
  it("reads JSONL and picks text and label columns", () => {
    const p = parseInput('{"text":"hello there","label":1}\n{"text":"bye now","label":0}\n');
    expect(p.format).toBe("jsonl");
    expect(p.rows).toHaveLength(2);
    expect(p.textColumn).toBe("text");
    expect(p.labelColumn).toBe("label");
    expect(p.rows[0].label).toBe("1");
  });

  it("reads quoted CSV with embedded commas, quotes and newlines", () => {
    expect(parseCsv('a,b\n"x, y","say ""hi""\nthere"\n')).toEqual([
      ["a", "b"],
      ["x, y", 'say "hi"\nthere'],
    ]);
    const p = parseInput("id,review\n1,\"great, really\"\n2,bad\n");
    expect(p.format).toBe("csv");
    expect(p.textColumn).toBe("review");
  });

  it("falls back to one text per line", () => {
    const p = parseInput("first line\n\nsecond line\n");
    expect(p.format).toBe("lines");
    expect(p.rows.map((r) => r.text)).toEqual(["first line", "second line"]);
  });

  it("caps rows and reports truncation", () => {
    const src = Array.from({ length: 30 }, (_, i) => `row ${i}`).join("\n");
    const p = parseInput(src, 10);
    expect(p.rows).toHaveLength(10);
    expect(p.truncated).toBe(true);
  });

  it("rejects empty and malformed input with a clear message", () => {
    expect(() => parseInput("   ")).toThrow(InputError);
    expect(() => parseInput('{"text":"ok"}\n{broken')).toThrow(/Line 2/);
    expect(() => parseInput("[1,2]")).toThrow(InputError);
  });
});
