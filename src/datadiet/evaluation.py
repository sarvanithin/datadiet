"""Model training and statistics used by the benchmark (scripts/experiment.py)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score

from datadiet.features import logistic_regression

# two-sided 95% Student t quantiles by degrees of freedom
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


@dataclass(frozen=True)
class Score:
    accuracy: float
    macro_f1: float


def score(y_true: np.ndarray, y_pred: np.ndarray) -> Score:
    return Score(float(accuracy_score(y_true, y_pred)), float(f1_score(y_true, y_pred, average="macro")))


def tfidf_lr(train_texts: list[str], train_y: np.ndarray, test_texts: list[str], test_y: np.ndarray, c: float = 4.0) -> Score:
    """TF-IDF (word 1-2 grams, fit on the training subset only) + logistic regression."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True, dtype=np.float32)
    x = vec.fit_transform(train_texts)
    clf = logistic_regression(c).fit(x, train_y)
    return score(test_y, clf.predict(vec.transform(test_texts)))


def embedding_lr(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray, c: float = 10.0) -> Score:
    """Logistic regression on frozen sentence embeddings."""
    clf = logistic_regression(c, max_iter=500).fit(train_x, train_y)
    return score(test_y, clf.predict(test_x))


def mean_ci(values: list[float] | np.ndarray) -> tuple[float, float]:
    """Mean and half-width of the 95% t confidence interval."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan")
    if v.size == 1:
        return float(v[0]), 0.0
    t = _T975.get(v.size - 1, 1.96)
    return float(v.mean()), float(t * v.std(ddof=1) / math.sqrt(v.size))


def budget_to_match(budgets: list[float], means: list[float], target: float) -> float | None:
    """Smallest budget at which the (linearly interpolated) mean curve reaches `target`.

    Returns None when the curve never reaches it within the measured budgets.
    """
    pts = sorted(zip(budgets, means))
    for i, (b, m) in enumerate(pts):
        if m >= target:
            if i == 0:
                return float(b)
            b0, m0 = pts[i - 1]
            return float(b0 + (target - m0) * (b - b0) / (m - m0))
    return None


def precision_recall(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    predicted = np.asarray(predicted, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    tp = int((predicted & truth).sum())
    p = tp / max(int(predicted.sum()), 1)
    r = tp / max(int(truth.sum()), 1)
    return {"precision": p, "recall": r, "tp": tp, "predicted": int(predicted.sum()), "actual": int(truth.sum())}
