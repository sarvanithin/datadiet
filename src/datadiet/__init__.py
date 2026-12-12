"""datadiet: curate training data down to a budget without losing accuracy."""

from datadiet.pipeline import CurationResult, PipelineConfig, curate

__all__ = ["CurationResult", "PipelineConfig", "curate"]
__version__ = "0.1.0"
