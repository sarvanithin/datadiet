"""Exact deduplication on a normalised-text hash. Keeps the first occurrence."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from datadiet.stages.base import Dataset, StageContext, StageOutcome
from datadiet.text import normalize


@dataclass
class ExactDedup:
    name: str = "exact_dedup"

    def run(self, ds: Dataset, idx: np.ndarray, ctx: StageContext) -> StageOutcome:
        seen: dict[bytes, int] = {}
        kept: list[int] = []
        removed: dict[int, str] = {}
        for i in idx.tolist():
            key = hashlib.blake2b(normalize(ds.texts[i]).encode("utf-8"), digest_size=12).digest()
            first = seen.get(key)
            if first is None:
                seen[key] = i
                kept.append(i)
            else:
                removed[i] = f"exact_duplicate_of:{first}"
        return StageOutcome(np.asarray(kept, dtype=np.int64), removed, {"unique": len(seen)})
