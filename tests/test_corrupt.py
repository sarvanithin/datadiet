import numpy as np

from datadiet.corrupt import CorruptionRecipe, corrupt, perturb


def test_recipe_counts_and_determinism(corpus):
    texts, labels = corpus
    a = corrupt(texts, labels, seed=7)
    b = corrupt(texts, labels, seed=7)
    n = len(texts)
    assert a.texts == b.texts and np.array_equal(a.labels, b.labels)
    assert (a.origin == "near_dup").sum() == round(0.15 * n)
    assert (a.origin == "junk").sum() == round(0.05 * n)
    assert a.flipped.sum() == round(0.10 * len(a))
    assert not np.any(a.flipped & (a.origin == "junk"))
    assert a.redundant.sum() == (a.origin == "near_dup").sum()  # each source copied once


def test_flips_change_labels_and_dups_keep_source_label(corpus):
    texts, labels = corpus
    c = corrupt(texts, labels, seed=1, recipe=CorruptionRecipe(noise_rate=0.0))
    dup = c.origin == "near_dup"
    assert np.array_equal(c.labels[dup], labels[c.source[dup]])
    c2 = corrupt(texts, labels, seed=1)
    keep = ~c2.flipped & (c2.origin != "junk")
    assert np.array_equal(c2.labels[keep], labels[c2.source[keep]])
    assert np.all(c2.labels[c2.flipped] != labels[c2.source[c2.flipped]])


def test_perturb_changes_text_but_stays_close():
    rng = np.random.default_rng(0)
    src = "Oil prices struck a fresh record on Thursday, spurred higher by renewed violence in Iraq"
    outs = [perturb(src, rng) for _ in range(20)]
    assert all(o != src for o in outs)
    assert all(0.75 * len(src.split()) <= len(o.split()) < len(src.split()) for o in outs)
