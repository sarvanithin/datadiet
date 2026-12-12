"""Near-duplicate removal with MinHash signatures and banded LSH.

Signatures use character 5-gram shingles of the normalised text, CRC32 shingle
hashes and the permutation family fmix32(h XOR seed_i). Rows that share an LSH
bucket are verified by estimated Jaccard similarity before being merged, and
clusters keep their earliest row.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from datadiet.stages.base import Dataset, StageContext, StageOutcome
from datadiet.text import minhash_signature, normalize, perm_seeds, shingle_hashes


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:  # smaller position becomes root so clusters keep earliest row
            self.parent[max(ra, rb)] = min(ra, rb)


def signatures(texts: list[str], num_perm: int = 128, k: int = 5) -> np.ndarray:
    seeds = perm_seeds(num_perm)
    out = np.empty((len(texts), num_perm), dtype=np.uint32)
    for row, t in enumerate(texts):
        out[row] = minhash_signature(shingle_hashes(normalize(t), k), seeds)
    return out


@dataclass
class MinHashDedup:
    num_perm: int = 128
    bands: int = 32
    threshold: float = 0.6  # estimated Jaccard needed to call a pair near-duplicate
    shingle_k: int = 5
    name: str = "minhash_dedup"

    def __post_init__(self) -> None:
        if self.num_perm % self.bands != 0:
            raise ValueError("num_perm must be divisible by bands")
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")

    def run(self, ds: Dataset, idx: np.ndarray, ctx: StageContext) -> StageOutcome:
        n = len(idx)
        sig = signatures([ds.texts[i] for i in idx.tolist()], self.num_perm, self.shingle_k)
        rows = self.num_perm // self.bands
        uf = _UnionFind(n)
        candidate_pairs = 0
        verified = 0
        for b in range(self.bands):
            band = np.ascontiguousarray(sig[:, b * rows : (b + 1) * rows])
            keys = band.view(np.dtype((np.void, band.dtype.itemsize * rows))).ravel()
            _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
            heads = first[inverse.ravel()]
            pos = np.nonzero(heads != np.arange(n))[0]
            if pos.size == 0:
                continue
            candidate_pairs += int(pos.size)
            sim = (sig[heads[pos]] == sig[pos]).mean(axis=1)
            for h, p in zip(heads[pos][sim >= self.threshold].tolist(), pos[sim >= self.threshold].tolist()):
                uf.union(h, p)
                verified += 1
        kept: list[int] = []
        removed: dict[int, str] = {}
        for pos in range(n):
            root = uf.find(pos)
            if root == pos:
                kept.append(int(idx[pos]))
            else:
                removed[int(idx[pos])] = f"near_duplicate_of:{int(idx[root])}"
        clusters = len({uf.find(p) for p in range(n) if uf.find(p) != p})
        stats = {"candidate_pairs": candidate_pairs, "verified_edges": verified, "dup_clusters": clusters}
        return StageOutcome(np.asarray(kept, dtype=np.int64), removed, stats)
