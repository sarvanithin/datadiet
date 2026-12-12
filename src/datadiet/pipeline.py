"""Run a sequence of stages and keep a full audit trail of what was removed and why."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from datadiet.stages import (
    Dataset,
    DiversitySelect,
    ExactDedup,
    LabelNoiseFilter,
    MinHashDedup,
    QualityFilter,
    Stage,
    StageContext,
)
from datadiet.stages.diversity import RandomSelect

STAGE_FACTORIES = {
    "exact": ExactDedup,
    "minhash": MinHashDedup,
    "quality": QualityFilter,
    "labelnoise": LabelNoiseFilter,
    "diversity": DiversitySelect,
    "random": RandomSelect,
}
DEFAULT_STAGES = ("exact", "minhash", "quality", "labelnoise", "diversity")
SELECTORS = {"diversity", "random"}


@dataclass
class PipelineConfig:
    stages: tuple[str, ...] = DEFAULT_STAGES
    budget: float | None = None  # fraction of the input rows to keep, in (0, 1]
    seed: int = 0
    overrides: dict[str, Stage] = field(default_factory=dict)  # name -> configured stage

    def validate(self) -> None:
        unknown = [s for s in self.stages if s not in STAGE_FACTORIES]
        if unknown:
            raise ValueError(f"unknown stages {unknown}; choose from {sorted(STAGE_FACTORIES)}")
        if self.budget is not None and not 0.0 < self.budget <= 1.0:
            raise ValueError("budget must be in (0, 1]")
        if sum(s in SELECTORS for s in self.stages) > 1:
            raise ValueError("use at most one selection stage")


@dataclass
class StageReport:
    name: str
    rows_in: int
    rows_out: int
    seconds: float
    stats: dict

    def as_dict(self) -> dict:
        return {
            "stage": self.name,
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "removed": self.rows_in - self.rows_out,
            "seconds": round(self.seconds, 3),
            "stats": self.stats,
        }


@dataclass
class CurationResult:
    kept: np.ndarray
    removed: dict[int, tuple[str, str]]  # index -> (stage, reason)
    reports: list[StageReport]
    rows_in: int
    target_size: int | None

    def summary(self) -> dict:
        return {
            "rows_in": self.rows_in,
            "rows_out": int(len(self.kept)),
            "target_size": self.target_size,
            "seconds_total": round(sum(r.seconds for r in self.reports), 3),
            "stages": [r.as_dict() for r in self.reports],
        }


def build_stage(name: str, overrides: dict[str, Stage]) -> Stage:
    return overrides.get(name) or STAGE_FACTORIES[name]()


def curate(texts: list[str], labels: np.ndarray | list[int] | None, config: PipelineConfig) -> CurationResult:
    config.validate()
    labels_arr = None if labels is None else np.asarray(labels, dtype=np.int64)
    ds = Dataset(list(texts), labels_arr)
    target = None if config.budget is None else max(1, int(round(config.budget * len(ds))))
    stages = list(config.stages)
    if target is not None and not any(s in SELECTORS for s in stages):
        stages.append("random")
    ctx = StageContext(seed=config.seed, target_size=target)
    idx = np.arange(len(ds), dtype=np.int64)
    removed: dict[int, tuple[str, str]] = {}
    reports: list[StageReport] = []
    for name in stages:
        stage = build_stage(name, config.overrides)
        t0 = time.perf_counter()
        out = stage.run(ds, idx, ctx)
        dt = time.perf_counter() - t0
        for i, reason in out.removed.items():
            removed[i] = (stage.name, reason)
        reports.append(StageReport(stage.name, len(idx), len(out.kept), dt, out.stats))
        idx = out.kept
    return CurationResult(idx, removed, reports, len(ds), target)
