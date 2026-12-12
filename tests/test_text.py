import numpy as np

from datadiet.text import fmix32, minhash_signature, normalize, perm_seeds, shingle_hashes, shingles


def _fmix32_ref(h: int) -> int:
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def test_normalize_case_punct_whitespace():
    assert normalize("  Hello,   WORLD!!  foo_bar ") == "hello world foo bar"
    assert normalize("Ｆｕｌｌｗｉｄｔｈ") == "fullwidth"
    assert normalize("") == ""


def test_fmix32_matches_scalar_reference():
    xs = np.array([0, 1, 2, 0xDEADBEEF, 0xFFFFFFFF], dtype=np.uint32)
    assert fmix32(xs).tolist() == [_fmix32_ref(int(x)) for x in xs]


def test_perm_seeds_deterministic_and_distinct():
    s = perm_seeds(128)
    assert s.dtype == np.uint32 and len(set(s.tolist())) == 128
    assert np.array_equal(s, perm_seeds(128))


def test_shingles_short_and_long():
    assert shingles("abc") == {"abc"}
    assert shingles("abcdef", 5) == {"abcde", "bcdef"}


def test_minhash_estimates_jaccard():
    a = normalize("the quick brown fox jumps over the lazy dog near the river bank today")
    b = normalize("the quick brown fox jumps over the lazy cat near the river bank today")
    sa, sb = shingles(a), shingles(b)
    true_j = len(sa & sb) / len(sa | sb)
    seeds = perm_seeds(256)
    est = np.mean(minhash_signature(shingle_hashes(a), seeds) == minhash_signature(shingle_hashes(b), seeds))
    assert abs(est - true_j) < 0.1


def test_minhash_agrees_with_datasketch_jaccard():
    datasketch = __import__("pytest").importorskip("datasketch")
    a = normalize("Oil prices struck a fresh record on Thursday, spurred higher by renewed violence in Iraq")
    b = normalize("oil prices struck a record on thursday spurred by renewed violence in iraq")
    seeds = perm_seeds(256)
    ours = np.mean(minhash_signature(shingle_hashes(a), seeds) == minhash_signature(shingle_hashes(b), seeds))
    m1, m2 = datasketch.MinHash(num_perm=256, seed=1), datasketch.MinHash(num_perm=256, seed=1)
    for s in shingles(a):
        m1.update(s.encode())
    for s in shingles(b):
        m2.update(s.encode())
    assert abs(ours - m1.jaccard(m2)) < 0.12
