from dataclasses import dataclass

from matplotlib.figure import Figure


@dataclass(frozen=True)
class ShapStabilityFigures:
    feature_frequencies: Figure
    importance_ranking: Figure
    combined_ranking: Figure
    feature_importance: Figure
    per_fold: Figure
    sample_beeswarm: Figure
