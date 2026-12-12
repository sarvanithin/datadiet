"""Confident-learning label issue detection (Northcutt et al., 2021), from scratch.

Inputs are noisy labels and out-of-fold predicted probabilities. Steps:
1. per-class threshold t_j = mean p(j | x) over rows labelled j;
2. confident joint C[i, j]: rows labelled i whose most likely class among those
   clearing their threshold is j;
3. calibrate C so row sums match the observed label counts, normalise to Q;
4. prune by noise rate: for each off-diagonal (i, j), flag the round(n * Q[i, j])
   rows labelled i with the largest margin p(j|x) - p(i|x);
5. optionally cap the flagged share of any one class, either absolutely or at
   `class_cap_ratio` times the overall flagged share (least self-confident kept).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LabelIssues:
    mask: np.ndarray  # bool, True = suspected wrong label
    suggested: np.ndarray  # argmax of pred_probs
    self_confidence: np.ndarray  # p(given label | x)
    thresholds: np.ndarray
    confident_joint: np.ndarray
    estimated_noise_rate: float


def confident_joint(labels: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = probs.shape[1]
    thresholds = np.array(
        [probs[labels == j, j].mean() if np.any(labels == j) else 1.0 for j in range(k)]
    )
    above = probs >= thresholds[None, :] - 1e-12
    masked = np.where(above, probs, -np.inf)
    has_any = above.any(axis=1)
    true_guess = masked.argmax(axis=1)
    cj = np.zeros((k, k), dtype=np.int64)
    np.add.at(cj, (labels[has_any], true_guess[has_any]), 1)
    return cj, thresholds


def find_label_issues(
    labels: np.ndarray,
    probs: np.ndarray,
    max_fraction: float = 0.5,
    max_class_fraction: float | None = None,
    class_cap_ratio: float | None = None,
) -> LabelIssues:
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[0] != labels.shape[0]:
        raise ValueError("probs must be (n, k) aligned with labels")
    n, k = probs.shape
    cj, thresholds = confident_joint(labels, probs)
    label_counts = np.bincount(labels, minlength=k).astype(np.float64)
    row_sums = cj.sum(axis=1, keepdims=True).astype(np.float64)
    calibrated = np.divide(cj, row_sums, out=np.zeros_like(cj, dtype=np.float64), where=row_sums > 0)
    calibrated *= label_counts[:, None]
    joint = calibrated / max(calibrated.sum(), 1.0)

    mask = np.zeros(n, dtype=bool)
    self_conf = probs[np.arange(n), labels]
    for i in range(k):
        rows = np.nonzero(labels == i)[0]
        if rows.size == 0:
            continue
        for j in range(k):
            if i == j:
                continue
            num = int(round(joint[i, j] * n))
            if num <= 0:
                continue
            margin = probs[rows, j] - probs[rows, i]
            order = np.argsort(-margin, kind="stable")[:num]
            chosen = rows[order]
            mask[chosen[margin[order] > 0]] = True  # never flag a row the model agrees with

    caps = []
    if max_class_fraction is not None:
        caps.append(max_class_fraction)
    if class_cap_ratio is not None and mask.any():
        caps.append(class_cap_ratio * float(mask.mean()))
    if caps:  # keep poorly calibrated minority classes from being gutted
        cap_frac = min(caps)
        for i in range(k):
            flagged = np.nonzero(mask & (labels == i))[0]
            limit = int(cap_frac * (labels == i).sum())
            if flagged.size > limit:
                drop = flagged[np.argsort(self_conf[flagged], kind="stable")[limit:]]
                mask[drop] = False

    cap = int(max_fraction * n)
    if mask.sum() > cap:  # safety valve: keep only the least self-confident rows
        flagged = np.nonzero(mask)[0]
        keep = flagged[np.argsort(self_conf[flagged], kind="stable")[:cap]]
        mask[:] = False
        mask[keep] = True
    off_diag = joint.sum() - np.trace(joint)
    return LabelIssues(mask, probs.argmax(axis=1), self_conf, thresholds, cj, float(off_diag))
