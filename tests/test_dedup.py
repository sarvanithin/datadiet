import numpy as np

from datadiet.stages import Dataset, ExactDedup, MinHashDedup, StageContext


def _run(stage, texts):
    return stage.run(Dataset(texts, None), np.arange(len(texts)), StageContext())


def test_exact_dedup_normalises_and_keeps_first():
    texts = ["Hello world, again.", "hello   WORLD again", "something else entirely", "Hello world again!"]
    out = _run(ExactDedup(), texts)
    assert out.kept.tolist() == [0, 2]
    assert out.removed == {1: "exact_duplicate_of:0", 3: "exact_duplicate_of:0"}


def test_minhash_catches_perturbed_copy_not_unrelated():
    base = "Oil prices struck a fresh record on Thursday, spurred higher by renewed violence in Iraq and fresh supply worries"
    texts = [
        base,
        "Stocks ended slightly higher on Friday but stayed near lows for the year as oil surged past 46 dollars",
        base.upper().replace("fresh ", "").replace(",", ""),  # case + punctuation + token drop
        "The home team won the final match of the season after a late goal from the captain",
    ]
    out = _run(MinHashDedup(), texts)
    assert out.kept.tolist() == [0, 1, 3]
    assert out.removed[2] == "near_duplicate_of:0"


def test_minhash_clusters_keep_earliest_row():
    t = "a long enough sentence about markets and banks and the price of oil this week in london"
    texts = ["unrelated words about football and a cup final", t, t + " today", t + " today ok"]
    out = _run(MinHashDedup(), texts)
    assert out.kept.tolist() == [0, 1]
    assert set(out.removed.values()) == {"near_duplicate_of:1"}


def test_minhash_respects_subset_indices():
    texts = ["same text here for the test", "x", "same text here for the test"]
    out = MinHashDedup().run(Dataset(texts, None), np.array([1, 2]), StageContext())
    assert out.kept.tolist() == [1, 2]


def test_minhash_validates_params():
    import pytest

    with pytest.raises(ValueError):
        MinHashDedup(num_perm=100, bands=32)
    with pytest.raises(ValueError):
        MinHashDedup(threshold=0)
