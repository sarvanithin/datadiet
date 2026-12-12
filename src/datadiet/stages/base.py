"""Shared types for pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Dataset:
    """Immutable view of the input rows. `labels` is None for unlabeled data."""

    texts: list[str]
    labels: np.ndarray | None

    def __post_init__(self) -> None:
        if self.labels is not None and len(self.labels) != len(self.texts):
            raise ValueError("texts and labels must have the same length")

    def __len__(self) -> int:
        return len(self.texts)


@dataclass
class StageContext:
    """Information a stage may need beyond its own config."""

    seed: int = 0
    target_size: int | None = None  # absolute row budget for selection stages
    cache: dict = field(default_factory=dict)  # shared lazily-built artefacts


@dataclass
class StageOutcome:
    kept: np.ndarray  # indices into the Dataset, sorted ascending
    removed: dict[int, str]  # index -> machine-readable reason
    stats: dict = field(default_factory=dict)


class Stage(Protocol):
    name: str

    def run(self, ds: Dataset, idx: np.ndarray, ctx: StageContext) -> StageOutcome: ...
