from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from ..result import ShapStabilityResult
from .feature_frequencies import draw_feature_frequencies
from .feature_importance import draw_feature_importance
from .fold_heatmap import draw_fold_heatmap
from .rankings import draw_combined_ranking, draw_importance_ranking
from .sample_beeswarm import plot_sample_beeswarm


@dataclass(frozen=True)
class ShapStabilityFigures:
    feature_frequencies: Figure
    importance_ranking: Figure
    combined_ranking: Figure
    feature_importance: Figure
    per_fold: Figure
    sample_beeswarm: Figure


@contextmanager
def plot_shap_stability(
    result: ShapStabilityResult, *, top_k: int, n_folds: int, max_display: int = 20
) -> Generator[ShapStabilityFigures]:
    """Create the SHAP stability plots and close them on exit."""
    if max_display < 1:
        raise ValueError("max_display must be positive")

    visible_feature_count = min(max_display, len(result.per_feature))
    height = max(4.3, 2.4 + 0.34 * visible_feature_count)

    with ExitStack() as cleanup:
        feature_frequencies = _create_figure(cleanup, height=height)
        draw_feature_frequencies(
            feature_frequencies,
            result.per_feature,
            max_display=max_display,
            top_k=top_k,
        )

        importance_ranking = _create_figure(cleanup, height=height)
        draw_importance_ranking(
            importance_ranking,
            result.per_feature,
            max_display=max_display,
            n_folds=n_folds,
        )

        combined_ranking = _create_figure(cleanup, height=height, width=12)
        draw_combined_ranking(
            combined_ranking,
            result.per_feature,
            max_display=max_display,
            top_k=top_k,
        )

        feature_importance = _create_figure(cleanup, height=height)
        draw_feature_importance(
            feature_importance,
            result.per_fold,
            result.per_feature,
            max_display=max_display,
        )

        per_fold = _create_figure(cleanup, height=height)
        draw_fold_heatmap(
            per_fold, result.per_fold, result.per_feature, max_display=max_display
        )

        sample_beeswarm = cleanup.enter_context(
            plot_sample_beeswarm(
                result.per_sample,
                result.per_feature,
                max_display=max_display,
                n_folds=n_folds,
            )
        )

        yield ShapStabilityFigures(
            feature_frequencies=feature_frequencies,
            importance_ranking=importance_ranking,
            combined_ranking=combined_ranking,
            feature_importance=feature_importance,
            per_fold=per_fold,
            sample_beeswarm=sample_beeswarm,
        )


def _create_figure(cleanup: ExitStack, *, height: float, width: float = 8.0) -> Figure:
    figure = plt.figure(figsize=(width, height), layout="constrained")
    cleanup.callback(plt.close, figure)
    return figure
