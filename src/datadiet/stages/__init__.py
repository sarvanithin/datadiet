"""Pluggable curation stages."""

from datadiet.stages.base import Dataset, Stage, StageContext, StageOutcome
from datadiet.stages.diversity import DiversitySelect
from datadiet.stages.exact import ExactDedup
from datadiet.stages.labelnoise import LabelNoiseFilter
from datadiet.stages.minhash import MinHashDedup
from datadiet.stages.quality import QualityFilter

__all__ = [
    "Dataset",
    "DiversitySelect",
    "ExactDedup",
    "LabelNoiseFilter",
    "MinHashDedup",
    "QualityFilter",
    "Stage",
    "StageContext",
    "StageOutcome",
]
