from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from ..result import ShapStabilityResult
from .feature_frequencies import draw_feature_frequencies
from .feature_importance import draw_feature_importance
from .fold_heatmap import draw_fold_heatmap, prepare_fold_matrices
from .sample_beeswarm import draw_sample_beeswarm


@dataclass(frozen=True)
class ShapStabilityFigures:
    feature_frequencies: Figure
    feature_importance: Figure
    per_fold: Figure
    sample_beeswarm: Figure


@contextmanager
def plot_shap_stability(
    result: ShapStabilityResult, *, max_display: int = 20
) -> Iterator[ShapStabilityFigures]:
    """Create the plots in the same feature order and close them on exit."""
    if max_display < 1:
        raise ValueError("max_display must be positive")

    displayed_features = result.per_feature.sort_values(
        ["top_k_frequency", "selection_frequency", "feature"],
        ascending=[False, False, True],
    ).head(max_display)
    feature_names = displayed_features["feature"].tolist()
    fold_importances, fold_top_k = prepare_fold_matrices(result.per_fold, feature_names)
    height = max(4.3, 2.4 + 0.34 * len(feature_names))
    heatmap_width = min(20.0, max(8.0, 4.0 + 0.28 * fold_importances.shape[1]))

    with ExitStack() as cleanup:
        feature_frequencies = _create_figure(cleanup, width=8.0, height=height)
        draw_feature_frequencies(feature_frequencies, displayed_features)

        feature_importance = _create_figure(cleanup, width=8.0, height=height)
        draw_feature_importance(feature_importance, result.per_fold, feature_names)

        per_fold = _create_figure(cleanup, width=heatmap_width, height=height)
        draw_fold_heatmap(per_fold, fold_importances, fold_top_k)

        sample_beeswarm = _create_figure(cleanup, width=8.0, height=height)
        draw_sample_beeswarm(sample_beeswarm, result.per_sample, feature_names)

        yield ShapStabilityFigures(
            feature_frequencies=feature_frequencies,
            feature_importance=feature_importance,
            per_fold=per_fold,
            sample_beeswarm=sample_beeswarm,
        )


def _create_figure(cleanup: ExitStack, *, width: float, height: float) -> Figure:
    figure = plt.figure(figsize=(width, height), layout="constrained")
    cleanup.callback(plt.close, figure)
    return figure
