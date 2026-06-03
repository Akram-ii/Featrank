"""featrank — Feature importance ranker for tabular datasets."""

__version__ = "0.1.0"
__all__ = ["run_rank", "RankResult", "FeatureResult"]

from featrank.core import run_rank, RankResult, FeatureResult  # noqa: F401
