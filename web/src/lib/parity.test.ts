import { describe, expect, it } from "vitest";
import fixture from "./__fixtures__/parity.json";
import { curate, exactDedup, minhashDedup, qualityFilter } from "./curate";
import { qualityReason } from "./quality";
import { crc32, minhashSignature, normalize, permSeeds, shingles } from "./text";

describe("TypeScript port matches the Python reference", () => {
  const seeds = permSeeds(128);

  it("generates the same permutation seeds", () => {
    expect(Array.from(seeds.slice(0, 8))).toEqual(fixture.seeds_head);
  });

  it.each(fixture.strings)("normalises, hashes and scores %#", (row) => {
    const norm = normalize(row.text);
    expect(norm).toBe(row.normalized);
    expect(crc32(norm)).toBe(row.crc32_of_normalized);
    expect(shingles(norm).size).toBe(row.num_shingles);
    expect(Array.from(minhashSignature(norm, seeds).slice(0, 16))).toEqual(row.signature_head);
    expect(qualityReason(row.text)).toBe(row.quality);
  });

  it("dedups and filters the same rows", () => {
    const t = fixture.dedup.texts;
    const all = t.map((_, i) => i);
    const ex = exactDedup(t, all);
    expect(ex.kept).toEqual(fixture.dedup.after_exact);
    const mh = minhashDedup(t, ex.kept);
    expect(mh.kept).toEqual(fixture.dedup.after_minhash);
    expect(qualityFilter(t, mh.kept).kept).toEqual(fixture.dedup.after_quality);
    const res = curate(t);
    const reasons = Object.fromEntries(
      res.removed.map((r) => [String(r.row), r.ofRow !== undefined ? `${r.reason}:${r.ofRow}` : r.reason]),
    );
    expect(reasons).toEqual(fixture.dedup.removed);
  });
});
