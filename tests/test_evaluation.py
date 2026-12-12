import numpy as np
import pytest

from datadiet.evaluation import budget_to_match, mean_ci, precision_recall


def test_mean_ci_uses_t_distribution():
    m, h = mean_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert m == 3.0
    assert h == pytest.approx(2.776 * np.std([1, 2, 3, 4, 5], ddof=1) / np.sqrt(5))
    assert mean_ci([0.5]) == (0.5, 0.0)


def test_budget_to_match_interpolates():
    assert budget_to_match([0.1, 0.25, 0.5, 1.0], [0.80, 0.85, 0.90, 0.92], 0.88) == pytest.approx(0.4)
    assert budget_to_match([0.1, 0.5], [0.95, 0.96], 0.9) == 0.1
    assert budget_to_match([0.1, 0.5], [0.80, 0.85], 0.9) is None


def test_precision_recall():
    pr = precision_recall(np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool))
    assert pr["precision"] == 0.5 and pr["recall"] == 0.5
