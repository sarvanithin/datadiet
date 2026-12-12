import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { curate } from "./curate";
import { parseInput } from "./parse";

describe("curate on the shipped demo sample", () => {
  const src = readFileSync(resolve(__dirname, "../../public/demo_sample.jsonl"), "utf8");
  const parsed = parseInput(src);
  const texts = parsed.rows.map((r) => r[parsed.textColumn]);

  it("partitions rows into kept and removed, each removed once", () => {
    const res = curate(texts);
    const removedRows = res.removed.map((r) => r.row);
    expect(new Set(removedRows).size).toBe(removedRows.length);
    expect(res.kept.length + removedRows.length).toBe(texts.length);
    expect(res.stages.map((s) => s.stage)).toEqual(["exact_dedup", "minhash_dedup", "quality_filter"]);
    for (const r of res.removed) if (r.ofRow !== undefined) expect(res.kept.includes(r.ofRow) || r.ofRow < r.row).toBe(true);
  });

  it("finds most of the planted near-duplicates and junk", () => {
    const res = curate(texts);
    const dups = res.removed.filter((r) => r.stage !== "quality_filter").length;
    // the sample has round(0.15 * 850) = 128 planted copies and round(0.05 * 850) = 42 junk rows
    expect(dups).toBeGreaterThan(110);
    expect(res.removed.filter((r) => r.stage === "quality_filter").length).toBeGreaterThan(20);
  });

  it("stricter thresholds remove fewer near-duplicates", () => {
    const loose = curate(texts, { numPerm: 128, bands: 32, threshold: 0.5, stages: ["minhash_dedup"] });
    const strict = curate(texts, { numPerm: 128, bands: 32, threshold: 0.9, stages: ["minhash_dedup"] });
    expect(strict.removed.length).toBeLessThan(loose.removed.length);
  });
});
