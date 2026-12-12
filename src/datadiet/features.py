"""Feature builders shared by the label-noise and diversity stages."""

from __future__ import annotations

import inspect

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize as l2_normalize


def tfidf(texts: list[str], max_features: int = 200_000) -> sparse.csr_matrix:
    """Word 1-2 gram TF-IDF with sublinear tf. Fit only on the texts given."""
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    try:
        return vec.fit_transform(texts).tocsr()
    except ValueError:  # vocabulary empty for tiny inputs: fall back to unigrams, min_df=1
        return TfidfVectorizer(sublinear_tf=True, dtype=np.float32).fit_transform(texts).tocsr()


def dense_embedding(x: sparse.csr_matrix, dims: int, seed: int) -> np.ndarray:
    """Truncated SVD (LSA) projection, L2-normalised rows."""
    dims = max(1, min(dims, x.shape[1] - 1, x.shape[0] - 1))
    z = TruncatedSVD(n_components=dims, random_state=seed, algorithm="randomized").fit_transform(x)
    return l2_normalize(z).astype(np.float32)


def logistic_regression(c: float, max_iter: int = 300) -> LogisticRegression:
    """Multinomial LR with inverse regularisation strength c, across sklearn versions.

    sklearn >= 1.10 deprecates `C` in favour of `alpha = 1 / C` (same objective).
    """
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / c, max_iter=max_iter)
    return LogisticRegression(C=c, max_iter=max_iter)
