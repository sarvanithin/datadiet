"""Sentence-embedding cache (all-MiniLM-L6-v2) keyed by exact text.

Stored as data/cache/<name>_texts.json + <name>_emb.npy so worker processes can
memory-map the matrix. Only texts missing from the cache are encoded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def paths(name: str) -> tuple[Path, Path]:
    return CACHE / f"{name}_texts.json", CACHE / f"{name}_emb.npy"


def ensure(name: str, texts: list[str], batch_size: int = 256) -> None:
    tpath, epath = paths(name)
    CACHE.mkdir(parents=True, exist_ok=True)
    known: list[str] = json.loads(tpath.read_text()) if tpath.exists() else []
    emb = np.load(epath) if epath.exists() else np.zeros((0, 384), dtype=np.float32)
    have = set(known)
    missing = sorted({t for t in texts if t not in have})
    if not missing:
        return
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL, device=device)
    print(f"[embed] {name}: encoding {len(missing)} new texts on {device}", flush=True)
    new = model.encode(missing, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    emb = np.vstack([emb, new.astype(np.float32)])
    known.extend(missing)
    np.save(epath, emb)
    tpath.write_text(json.dumps(known))


class EmbeddingLookup:
    def __init__(self, name: str) -> None:
        tpath, epath = paths(name)
        self.matrix = np.load(epath, mmap_mode="r")
        self.row = {t: i for i, t in enumerate(json.loads(tpath.read_text()))}

    def rows(self, texts: list[str]) -> np.ndarray:
        return np.fromiter((self.row[t] for t in texts), dtype=np.int64, count=len(texts))

    def take(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self.matrix[rows])
