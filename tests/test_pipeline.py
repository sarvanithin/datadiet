import numpy as np
import pytest

from datadiet import PipelineConfig, curate
from datadiet.corrupt import CorruptionRecipe, corrupt
from datadiet.stages import LabelNoiseFilter


def test_kept_and_removed_partition_input(corpus):
    texts, labels = corpus
    texts = texts + [texts[0], texts[1].upper(), "Read more"]
    labels = np.concatenate([labels, labels[:2], [0]])
    res = curate(texts, labels, PipelineConfig(budget=0.5, seed=0))
    assert len(res.kept) + len(res.removed) == len(texts)
    assert set(res.kept.tolist()).isdisjoint(res.removed)
    assert len(res.kept) == round(0.5 * len(texts))
    stages = {s for s, _ in res.removed.values()}
    assert {"exact_dedup", "quality_filter", "diversity_select"} <= stages
    assert res.removed[len(texts) - 1] == ("quality_filter", "too_short")


def test_random_fill_added_when_no_selector(corpus):
    texts, labels = corpus
    res = curate(texts, labels, PipelineConfig(stages=("exact",), budget=0.25))
    assert [r.name for r in res.reports] == ["exact_dedup", "random_select"]
    assert len(res.kept) == 45


def test_label_noise_stage_finds_flips(corpus):
    texts, labels = corpus
    c = corrupt(texts, labels, seed=0, recipe=CorruptionRecipe(dup_rate=0, junk_rate=0, noise_rate=0.1))
    res = curate(c.texts, c.labels, PipelineConfig(stages=("labelnoise",), overrides={"labelnoise": LabelNoiseFilter(folds=3)}))
    flagged = np.array(sorted(res.removed))
    assert len(flagged) > 0 and c.flipped[flagged].mean() > 0.6


def test_unlabeled_skips_label_noise(corpus):
    texts, _ = corpus
    res = curate(texts, None, PipelineConfig(stages=("exact", "labelnoise")))
    assert res.reports[1].stats == {"skipped": "no labels"}


@pytest.mark.parametrize(
    "cfg",
    [PipelineConfig(stages=("nope",)), PipelineConfig(budget=0), PipelineConfig(budget=1.5),
     PipelineConfig(stages=("random", "diversity"))],
)
def test_config_validation(cfg, corpus):
    with pytest.raises(ValueError):
        curate(corpus[0], corpus[1], cfg)
