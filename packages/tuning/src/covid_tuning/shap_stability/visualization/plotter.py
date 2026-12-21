from collections.abc import Generator
from contextlib import ExitStack, contextmanager

from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from ..ranking import select_features_by_frequency
from ..result import ShapStabilityResult
from .figures import ShapStabilityFigures
from .plots.combined_ranking import CombinedRankingPlot
from .plots.feature_frequencies import FeatureFrequenciesPlot
from .plots.feature_importance import FeatureImportancePlot
from .plots.fold_heatmap import FoldHeatmapPlot
from .plots.importance_ranking import ImportanceRankingPlot
from .plots.sample_beeswarm import SampleBeeswarmPlot
from .spec import ShapPlotSpec


class ShapStabilityPlotter:
    def __init__(self, spec: ShapPlotSpec) -> None:
        self._spec = spec

    @contextmanager
    def plot(self, result: ShapStabilityResult) -> Generator[ShapStabilityFigures]:
        """Keep all six figures open only for the duration of the context."""
        features = select_features_by_frequency(
            result.per_feature, max_display=self._spec.max_display
        )
        feature_names = features["feature"].tolist()

        with ExitStack() as cleanup:
            figures = self._create_figures(cleanup, len(features))
            FeatureFrequenciesPlot(self._spec).draw(
                figures.feature_frequencies, features
            )
            ImportanceRankingPlot(self._spec).draw(
                figures.importance_ranking, result.per_feature
            )
            CombinedRankingPlot(self._spec).draw(
                figures.combined_ranking, result.per_feature
            )
            FeatureImportancePlot(feature_names).draw(
                figures.feature_importance, result.per_fold
            )
            FoldHeatmapPlot(feature_names).draw(figures.per_fold, result.per_fold)
            SampleBeeswarmPlot(self._spec).draw(
                figures.sample_beeswarm, result.per_sample, result.per_feature
            )
            yield figures

    @staticmethod
    def _create_figures(cleanup: ExitStack, visible_count: int) -> ShapStabilityFigures:
        height = max(4.3, 2.4 + 0.34 * visible_count)

        def create(width: float = 8.0, *, constrained: bool = True) -> Figure:
            figure = plt.figure(
                figsize=(width, height), layout="constrained" if constrained else None
            )
            cleanup.callback(plt.close, figure)
            return figure

        return ShapStabilityFigures(
            feature_frequencies=create(),
            importance_ranking=create(),
            combined_ranking=create(width=12),
            feature_importance=create(),
            per_fold=create(),
            sample_beeswarm=create(constrained=False),
        )
