"""Budgeted selection stages.

DiversitySelect: class quotas (proportional or equal), then per class k-means on
an LSA embedding of TF-IDF, then a per-cluster allocation proportional to
size**alpha (alpha=1 is cluster-stratified sampling, alpha<1 spreads the budget
toward small clusters, i.e. rarer kinds of example). Rows inside a cluster are
sampled uniformly.

RandomSelect: uniform sampling to the budget, used for single-stage ablations.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from datadiet.features import dense_embedding, tfidf
from datadiet.stages.base import Dataset, StageContext, StageOutcome


def allocate(target: int, weights: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """Split `target` into integers proportional to `weights`, each <= cap.

    Largest-remainder rounding, then water-filling of anything a capped bucket
    could not absorb. Returns an int array that sums to min(target, caps.sum()).
    """
    caps = caps.astype(np.int64)
    target = int(min(target, caps.sum()))
    out = np.zeros_like(caps)
    w = np.where(caps > 0, weights.astype(np.float64), 0.0)
    remaining = target
    while remaining > 0:
        open_ = out < caps
        share = np.where(open_, w, 0.0)
        if share.sum() <= 0:
            share = open_.astype(np.float64)
        raw = remaining * share / share.sum()
        floor = np.floor(raw).astype(np.int64)
        add = np.minimum(floor, caps - out)
        out += add
        remaining -= int(add.sum())
        if remaining > 0 and np.array_equal(add, floor):  # nothing capped: largest remainder
            for j in np.argsort(-(raw - floor), kind="stable"):
                if remaining == 0:
                    break
                if out[j] < caps[j]:
                    out[j] += 1
                    remaining -= 1
    return out


def class_quotas(labels: np.ndarray, target: int, mode: str) -> dict[int, int]:
    classes, counts = np.unique(labels, return_counts=True)
    weights = counts if mode == "proportional" else np.ones_like(counts)
    q = allocate(target, weights, counts)
    return {int(c): int(v) for c, v in zip(classes, q)}


@dataclass
class RandomSelect:
    name: str = "random_select"

    def run(self, ds: Dataset, idx: np.ndarray, ctx: StageContext) -> StageOutcome:
        target = ctx.target_size
        if target is None or target >= len(idx):
            return StageOutcome(idx, {}, {"selected": len(idx)})
        rng = np.random.default_rng(ctx.seed)
        chosen = np.sort(rng.choice(idx, size=target, replace=False))
        dropped = np.setdiff1d(idx, chosen)
        return StageOutcome(chosen, {int(i): "over_budget" for i in dropped}, {"selected": target})


@dataclass
class DiversitySelect:
    svd_dims: int = 64
    max_clusters_per_class: int = 64
    rows_per_cluster: int = 40  # target average selected rows per cluster
    alpha: float = 0.5
    balance: Literal["proportional", "equal"] = "proportional"
    name: str = "diversity_select"

    def run(self, ds: Dataset, idx: np.ndarray, ctx: StageContext) -> StageOutcome:
        target = ctx.target_size
        if target is None or target >= len(idx):
            return StageOutcome(idx, {}, {"selected": len(idx), "note": "budget covers all rows"})
        rng = np.random.default_rng(ctx.seed)
        labels = ds.labels[idx] if ds.labels is not None else np.zeros(len(idx), dtype=np.int64)
        quotas = class_quotas(labels, target, self.balance)
        key = ("lsa", self.svd_dims, ctx.seed, hashlib.blake2b(idx.tobytes(), digest_size=16).digest())
        emb = ctx.cache.get(key)
        if emb is None:  # same rows and seed give the same embedding, so reuse it across budgets
            emb = dense_embedding(tfidf([ds.texts[i] for i in idx.tolist()]), self.svd_dims, ctx.seed)
            ctx.cache[key] = emb
        chosen: list[np.ndarray] = []
        n_clusters_total = 0
        for cls, quota in quotas.items():
            members = np.nonzero(labels == cls)[0]
            if quota <= 0:
                continue
            if quota >= len(members):
                chosen.append(members)
                continue
            k = int(np.clip(quota // self.rows_per_cluster, 1, self.max_clusters_per_class))
            k = min(k, len(members))
            assign = (
                MiniBatchKMeans(n_clusters=k, random_state=ctx.seed, n_init=3, batch_size=4096)
                .fit_predict(emb[members])
                if k > 1
                else np.zeros(len(members), dtype=np.int64)
            )
            sizes = np.bincount(assign, minlength=k)
            per_cluster = allocate(quota, sizes.astype(np.float64) ** self.alpha, sizes)
            n_clusters_total += k
            for c in range(k):
                pool = members[assign == c]
                if per_cluster[c] > 0:
                    chosen.append(rng.choice(pool, size=int(per_cluster[c]), replace=False))
        pos = np.sort(np.concatenate(chosen)) if chosen else np.zeros(0, dtype=np.int64)
        kept = idx[pos]
        dropped = np.setdiff1d(idx, kept)
        stats = {"selected": int(len(kept)), "clusters": n_clusters_total, "class_quotas": quotas}
        return StageOutcome(kept, {int(i): "over_budget" for i in dropped}, stats)
