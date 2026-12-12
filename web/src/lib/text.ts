// Port of src/datadiet/text.py. Keep the two in lockstep; parity.test.ts checks them.

const NON_WORD = /[^\p{L}\p{N}\s]|_/gu;
const WS = /\s+/gu;

export function normalize(text: string): string {
  return text.normalize("NFKC").toLowerCase().replace(NON_WORD, " ").replace(WS, " ").trim();
}

export function fmix32(x: number): number {
  let h = x >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

export function permSeeds(numPerm: number): Uint32Array {
  const out = new Uint32Array(numPerm);
  for (let i = 0; i < numPerm; i++) out[i] = fmix32(Math.imul(i + 1, 0x9e3779b1) >>> 0);
  return out;
}

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

const encoder = new TextEncoder();

export function crc32(s: string): number {
  const bytes = encoder.encode(s);
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** Distinct character k-grams over code points (not UTF-16 units). */
export function shingles(norm: string, k = 5): Set<string> {
  const cps = Array.from(norm);
  if (cps.length <= k) return new Set([norm]);
  const out = new Set<string>();
  for (let i = 0; i + k <= cps.length; i++) out.add(cps.slice(i, i + k).join(""));
  return out;
}

export function minhashSignature(norm: string, seeds: Uint32Array, k = 5): Uint32Array {
  const sig = new Uint32Array(seeds.length).fill(0xffffffff);
  for (const sh of shingles(norm, k)) {
    const h = crc32(sh);
    for (let i = 0; i < seeds.length; i++) {
      const v = fmix32((h ^ seeds[i]) >>> 0);
      if (v < sig[i]) sig[i] = v;
    }
  }
  return sig;
}
