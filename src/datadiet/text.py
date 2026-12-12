"""Text normalisation and hashing primitives.

These functions are mirrored line for line in the TypeScript port
(web/src/lib/text.ts). Parity is checked by tests against a shared fixture,
so change both sides together.
"""

from __future__ import annotations

import re
import unicodedata
import zlib

import numpy as np

_NON_WORD = re.compile(r"[^\w\s]|_", re.UNICODE)
_WS = re.compile(r"\s+", re.UNICODE)
MASK32 = 0xFFFFFFFF


def normalize(text: str) -> str:
    """NFKC, lowercase, punctuation to space, collapse whitespace, strip."""
    t = unicodedata.normalize("NFKC", text).lower()
    t = _NON_WORD.sub(" ", t)
    return _WS.sub(" ", t).strip()


def fmix32(h: np.ndarray) -> np.ndarray:
    """MurmurHash3 32-bit finaliser, vectorised over uint32 arrays."""
    h = h.astype(np.uint32, copy=True)
    h ^= h >> np.uint32(16)
    h *= np.uint32(0x85EBCA6B)
    h ^= h >> np.uint32(13)
    h *= np.uint32(0xC2B2AE35)
    h ^= h >> np.uint32(16)
    return h


def perm_seeds(num_perm: int) -> np.ndarray:
    """Deterministic per-permutation seeds: fmix32((i + 1) * golden mod 2^32)."""
    i = np.arange(1, num_perm + 1, dtype=np.uint64)
    return fmix32(((i * np.uint64(0x9E3779B1)) & np.uint64(MASK32)).astype(np.uint32))


def shingles(norm: str, k: int = 5) -> set[str]:
    """Character k-grams of an already normalised string."""
    if len(norm) <= k:
        return {norm}
    return {norm[i : i + k] for i in range(len(norm) - k + 1)}


def shingle_hashes(norm: str, k: int = 5) -> np.ndarray:
    """CRC32 of each distinct shingle's UTF-8 bytes, as uint32."""
    return np.fromiter(
        (zlib.crc32(s.encode("utf-8")) for s in shingles(norm, k)), dtype=np.uint32
    )


def minhash_signature(hashes: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """MinHash signature: min over shingles of fmix32(hash XOR seed)."""
    if hashes.size == 0:
        return np.full(seeds.shape, MASK32, dtype=np.uint32)
    mixed = fmix32(hashes[:, None] ^ seeds[None, :])
    return mixed.min(axis=0)
