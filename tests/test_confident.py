import numpy as np
import pytest

from datadiet.confident import confident_joint, find_label_issues


def _synthetic(n=3000, k=4, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.integers(k, size=n)
    logits = rng.normal(0, 1, size=(n, k))
    logits[np.arange(n), true] += 3.0
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    labels = true.copy()
    flip = rng.random(n) < noise
    labels[flip] = (labels[flip] + rng.integers(1, k, size=flip.sum())) % k
    return labels, probs, flip


def test_detects_flipped_labels_with_high_precision_and_recall():
    labels, probs, flip = _synthetic()
    issues = find_label_issues(labels, probs)
    tp = (issues.mask & flip).sum()
    assert tp / issues.mask.sum() > 0.8
    assert tp / flip.sum() > 0.7
    assert 0.05 < issues.estimated_noise_rate < 0.2


def test_clean_labels_flag_little():
    labels, probs, _ = _synthetic(noise=0.0)
    issues = find_label_issues(labels, probs)
    assert issues.mask.mean() < 0.03


def test_confident_joint_counts():
    labels = np.array([0, 0, 1, 1])
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.1, 0.9], [0.3, 0.7]])
    cj, t = confident_joint(labels, probs)
    assert np.allclose(t, [0.55, 0.8])
    assert cj.tolist() == [[1, 1], [0, 1]]


def test_max_fraction_cap_and_shape_validation():
    labels, probs, _ = _synthetic(noise=0.4)
    assert find_label_issues(labels, probs, max_fraction=0.05).mask.sum() <= 150
    with pytest.raises(ValueError):
        find_label_issues(labels[:10], probs)
