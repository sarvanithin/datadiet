import numpy as np
import pytest

from datadiet.stages import Dataset, DiversitySelect, StageContext
from datadiet.stages.diversity import RandomSelect, allocate, class_quotas


@pytest.mark.parametrize("target", [0, 1, 7, 50, 99, 1000])
def test_allocate_sums_and_respects_caps(target):
    caps = np.array([10, 50, 3, 40])
    out = allocate(target, np.array([1.0, 5.0, 1.0, 0.5]), caps)
    assert out.sum() == min(target, caps.sum())
    assert np.all(out <= caps) and np.all(out >= 0)


def test_class_quotas_modes():
    labels = np.array([0] * 80 + [1] * 15 + [2] * 5)
    assert class_quotas(labels, 50, "proportional") == {0: 40, 1: 8, 2: 2}
    eq = class_quotas(labels, 30, "equal")
    assert eq[2] == 5  # capped at availability, remainder redistributed
    assert sum(eq.values()) == 30


def test_diversity_select_hits_budget_and_class_mix(corpus):
    texts, labels = corpus
    ds = Dataset(texts, labels)
    out = DiversitySelect(rows_per_cluster=5).run(ds, np.arange(len(texts)), StageContext(seed=1, target_size=60))
    assert len(out.kept) == 60
    assert np.bincount(labels[out.kept]).tolist() == [20, 20, 20]
    assert len(out.removed) == len(texts) - 60
    assert np.all(np.diff(out.kept) > 0)


def test_selection_is_noop_without_budget(corpus):
    texts, labels = corpus
    idx = np.arange(len(texts))
    for stage in (DiversitySelect(), RandomSelect()):
        out = stage.run(Dataset(texts, labels), idx, StageContext(target_size=None))
        assert np.array_equal(out.kept, idx)


def test_random_select_deterministic(corpus):
    texts, labels = corpus
    a = RandomSelect().run(Dataset(texts, labels), np.arange(len(texts)), StageContext(seed=3, target_size=40))
    b = RandomSelect().run(Dataset(texts, labels), np.arange(len(texts)), StageContext(seed=3, target_size=40))
    assert np.array_equal(a.kept, b.kept) and len(a.kept) == 40
