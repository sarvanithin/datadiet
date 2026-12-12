// In-browser curation: exact dedup -> MinHash/LSH near-dup -> quality filters.
// Mirrors the first three stages of the Python pipeline (label-noise and
// diversity selection need model training and are not run in the browser).

import { qualityReason, type QualityReason } from "./quality";
import { minhashSignature, normalize, permSeeds } from "./text";

export type StageName = "exact_dedup" | "minhash_dedup" | "quality_filter";

export interface Removal {
  row: number;
  stage: StageName;
  reason: string; // "exact_duplicate_of" | "near_duplicate_of" | QualityReason
  ofRow?: number; // representative row for duplicates
  similarity?: number; // estimated Jaccard for near-duplicates
}

export interface StageSummary {
  stage: StageName;
  rowsIn: number;
  rowsOut: number;
  ms: number;
}

export interface CurateOptions {
  numPerm: number;
  bands: number;
  threshold: number;
  stages: StageName[];
}

export const DEFAULT_OPTIONS: CurateOptions = {
  numPerm: 128,
  bands: 32,
  threshold: 0.6,
  stages: ["exact_dedup", "minhash_dedup", "quality_filter"],
};

export interface CurateResult {
  kept: number[];
  removed: Removal[];
  stages: StageSummary[];
}

class UnionFind {
  parent: Int32Array;
  constructor(n: number) {
    this.parent = new Int32Array(n);
    for (let i = 0; i < n; i++) this.parent[i] = i;
  }
  find(x: number): number {
    while (this.parent[x] !== x) {
      this.parent[x] = this.parent[this.parent[x]];
      x = this.parent[x];
    }
    return x;
  }
  union(a: number, b: number): void {
    const ra = this.find(a);
    const rb = this.find(b);
    if (ra !== rb) this.parent[Math.max(ra, rb)] = Math.min(ra, rb);
  }
}

export function exactDedup(texts: string[], idx: number[]): { kept: number[]; removed: Removal[] } {
  const seen = new Map<string, number>();
  const kept: number[] = [];
  const removed: Removal[] = [];
  for (const i of idx) {
    const key = normalize(texts[i]);
    const first = seen.get(key);
    if (first === undefined) {
      seen.set(key, i);
      kept.push(i);
    } else removed.push({ row: i, stage: "exact_dedup", reason: "exact_duplicate_of", ofRow: first });
  }
  return { kept, removed };
}

function agreement(a: Uint32Array, b: Uint32Array): number {
  let same = 0;
  for (let i = 0; i < a.length; i++) if (a[i] === b[i]) same++;
  return same / a.length;
}

export function minhashDedup(
  texts: string[],
  idx: number[],
  opts: Pick<CurateOptions, "numPerm" | "bands" | "threshold"> = DEFAULT_OPTIONS,
): { kept: number[]; removed: Removal[] } {
  if (opts.numPerm % opts.bands !== 0) throw new Error("numPerm must be divisible by bands");
  const seeds = permSeeds(opts.numPerm);
  const sigs = idx.map((i) => minhashSignature(normalize(texts[i]), seeds));
  const n = idx.length;
  const rows = opts.numPerm / opts.bands;
  const uf = new UnionFind(n);
  for (let b = 0; b < opts.bands; b++) {
    const heads = new Map<string, number>();
    for (let p = 0; p < n; p++) {
      const key = Array.prototype.join.call(sigs[p].subarray(b * rows, (b + 1) * rows), ",");
      const head = heads.get(key);
      if (head === undefined) heads.set(key, p);
      else if (agreement(sigs[head], sigs[p]) >= opts.threshold) uf.union(head, p);
    }
  }
  const kept: number[] = [];
  const removed: Removal[] = [];
  for (let p = 0; p < n; p++) {
    const root = uf.find(p);
    if (root === p) kept.push(idx[p]);
    else
      removed.push({
        row: idx[p],
        stage: "minhash_dedup",
        reason: "near_duplicate_of",
        ofRow: idx[root],
        similarity: agreement(sigs[root], sigs[p]),
      });
  }
  return { kept, removed };
}

export function qualityFilter(texts: string[], idx: number[]): { kept: number[]; removed: Removal[] } {
  const kept: number[] = [];
  const removed: Removal[] = [];
  for (const i of idx) {
    const r: QualityReason | null = qualityReason(texts[i]);
    if (r === null) kept.push(i);
    else removed.push({ row: i, stage: "quality_filter", reason: r });
  }
  return { kept, removed };
}

export function curate(texts: string[], opts: CurateOptions = DEFAULT_OPTIONS): CurateResult {
  let idx = texts.map((_, i) => i);
  const removed: Removal[] = [];
  const stages: StageSummary[] = [];
  for (const stage of opts.stages) {
    const t0 = performance.now();
    const out =
      stage === "exact_dedup"
        ? exactDedup(texts, idx)
        : stage === "minhash_dedup"
          ? minhashDedup(texts, idx, opts)
          : qualityFilter(texts, idx);
    stages.push({ stage, rowsIn: idx.length, rowsOut: out.kept.length, ms: performance.now() - t0 });
    removed.push(...out.removed);
    idx = out.kept;
  }
  return { kept: idx, removed, stages };
}
