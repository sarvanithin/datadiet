"""Label-noise filter: out-of-fold probabilities from TF-IDF + logistic regression,
then confident learning (datadiet.confident) to flag likely mislabelled rows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from datadiet.confident import find_label_issues
from datadiet.features import logistic_regression, tfidf
from datadiet.stages.base import Dataset, StageContext, StageOutcome


def _fit_fold(x, labels: np.ndarray, train: np.ndarray, held: np.ndarray, c: float, k: int):
    clf = logistic_regression(c)
    clf.fit(x[train], labels[train])
    out = np.zeros((len(held), k), dtype=np.float64)
    out[:, clf.classes_] = clf.predict_proba(x[held])
    return held, out


def out_of_fold_probs(
    x, labels: np.ndarray, folds: int, seed: int, c: float = 4.0, n_jobs: int = 1
) -> np.ndarray:
    """Out-of-fold class probabilities: every row is scored by a model that never saw it."""
    k = int(labels.max()) + 1
    probs = np.zeros((len(labels), k), dtype=np.float64)
    folds = max(2, min(folds, int(np.bincount(labels).min())))
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    jobs = (delayed(_fit_fold)(x, labels, tr, he, c, k) for tr, he in skf.split(np.zeros(len(labels)), labels))
    for held, p in Parallel(n_jobs=n_jobs, prefer="threads")(jobs):
        probs[held] = p
    return probs


@dataclass
class LabelNoiseFilter:
    folds: int = 5
    c: float = 4.0
    max_fraction: float = 0.3
    max_class_fraction: float | None = None
    # no class may lose more than 1.5x the overall flagged share; protects minority
    # classes whose probabilities are poorly calibrated (see README, improvement pass 1)
    class_cap_ratio: float | None = 1.5
    min_rows: int = 50
    n_jobs: int = 1
    name: str = "label_noise"

    def run(self, ds: Dataset, idx: np.ndarray, ctx: StageContext) -> StageOutcome:
        if ds.labels is None:
            return StageOutcome(idx, {}, {"skipped": "no labels"})
        labels_full = ds.labels[idx]
        classes, labels = np.unique(labels_full, return_inverse=True)
        if len(idx) < self.min_rows or len(classes) < 2 or np.bincount(labels).min() < 2:
            return StageOutcome(idx, {}, {"skipped": "too few rows or classes"})
        x = tfidf([ds.texts[i] for i in idx.tolist()])
        probs = out_of_fold_probs(x, labels, self.folds, ctx.seed, self.c, self.n_jobs)
        issues = find_label_issues(labels, probs, self.max_fraction, self.max_class_fraction, self.class_cap_ratio)
        removed = {
            int(idx[p]): f"label_issue:given={classes[labels[p]]},suggested={classes[issues.suggested[p]]}"
            for p in np.nonzero(issues.mask)[0].tolist()
        }
        kept = idx[~issues.mask]
        ctx.cache["oof_probs"] = (idx, probs)
        stats = {
            "flagged": int(issues.mask.sum()),
            "estimated_noise_rate": round(issues.estimated_noise_rate, 4),
            "oof_accuracy": round(float((probs.argmax(1) == labels).mean()), 4),
            "flagged_by_class": {str(classes[c]): int((issues.mask & (labels == c)).sum()) for c in range(len(classes))},
        }
        return StageOutcome(kept, removed, stats)
