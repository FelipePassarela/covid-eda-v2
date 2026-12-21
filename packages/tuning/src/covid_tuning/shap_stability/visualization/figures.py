from dataclasses import dataclass
from typing import Self

from matplotlib.figure import Figure

from ..ranking import select_features_by_frequency
from ..result import ShapStabilityResult
from .plots.combined_ranking import CombinedRankingPlot
from .plots.feature_frequencies import FeatureFrequenciesPlot
from .plots.feature_importance import FeatureImportancePlot
from .plots.fold_heatmap import FoldHeatmapPlot
from .plots.importance_ranking import ImportanceRankingPlot
from .plots.sample_beeswarm import SampleBeeswarmPlot
from .spec import ShapPlotSpec


@dataclass(frozen=True)
class ShapStabilityFigures:
    feature_frequencies: Figure
    importance_ranking: Figure
    combined_ranking: Figure
    feature_importance: Figure
    per_fold: Figure
    sample_beeswarm: Figure

    @classmethod
    def from_result(cls, result: ShapStabilityResult, spec: ShapPlotSpec) -> Self:
        """Build independent figures, sharing the frequency order where applicable."""
        features = select_features_by_frequency(
            result.per_feature, max_display=spec.max_display
        )
        feature_names = features["feature"].tolist()
        return cls(
            feature_frequencies=FeatureFrequenciesPlot(spec).draw(features),
            importance_ranking=ImportanceRankingPlot(spec).draw(result.per_feature),
            combined_ranking=CombinedRankingPlot(spec).draw(result.per_feature),
            feature_importance=FeatureImportancePlot(feature_names).draw(
                result.per_fold
            ),
            per_fold=FoldHeatmapPlot(feature_names).draw(result.per_fold),
            sample_beeswarm=SampleBeeswarmPlot(spec).draw(
                result.per_sample, result.per_feature
            ),
        )
