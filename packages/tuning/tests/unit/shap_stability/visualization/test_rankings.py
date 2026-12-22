import pytest
from matplotlib.axes import Axes
from matplotlib.container import BarContainer

from covid_tuning.shap_stability.ranking import rank_features
from covid_tuning.shap_stability.result import ShapStabilityResult
from covid_tuning.shap_stability.visualization import ShapPlotSpec
from covid_tuning.shap_stability.visualization.plots.combined_ranking import (
    CombinedRankingPlot,
)
from covid_tuning.shap_stability.visualization.plots.importance_ranking import (
    ImportanceRankingPlot,
)


def test_importance_includes_rare_feature_before_display_limit(
    stability_result: ShapStabilityResult,
) -> None:
    plot = ImportanceRankingPlot(ShapPlotSpec(top_k=1, n_folds=4, max_display=2))
    figure = plot.draw(stability_result.per_feature)
    (importance,) = figure.axes
    assert [tick.get_text() for tick in importance.get_yticklabels()] == [
        "locus_c (1/4)",
        "locus_a (3/4)",
    ]
    assert _bar_widths(importance) == pytest.approx([0.4, 0.3])


def test_combined_ranking_aligns_all_panels_by_top_k_importance(
    stability_result: ShapStabilityResult,
) -> None:
    plot = CombinedRankingPlot(ShapPlotSpec(top_k=1, n_folds=4, max_display=2))
    figure = plot.draw(stability_result.per_feature)
    selection, top_k, shap = figure.axes
    assert [tick.get_text() for tick in selection.get_yticklabels()] == [
        "locus_a",
        "locus_c",
    ]
    assert _bar_widths(selection) == [0.75, 0.25]
    assert _bar_widths(top_k) == [0.50, 0.25]
    assert _bar_widths(shap) == pytest.approx([0.3, 0.4])


def test_combined_ranking_breaks_score_ties_by_top_k_then_selection(
    stability_result: ShapStabilityResult,
) -> None:
    features = stability_result.per_feature.assign(
        top_k_importance=0.1,
        top_k_frequency=[0.5, 0.25, 0.25],
        selection_frequency=[0.5, 1.0, 0.75],
    )
    plot = CombinedRankingPlot(ShapPlotSpec(top_k=1, n_folds=4, max_display=2))
    figure = plot.draw(features)
    labels = figure.axes[0].get_yticklabels()
    assert [label.get_text() for label in labels] == ["locus_c", "locus_b"]


@pytest.mark.parametrize("plot_type", [ImportanceRankingPlot, CombinedRankingPlot])
def test_equal_indicators_use_feature_name_for_display(
    stability_result: ShapStabilityResult,
    plot_type: type[ImportanceRankingPlot] | type[CombinedRankingPlot],
) -> None:
    tied = stability_result.per_feature.assign(
        selection_frequency=0.5,
        top_k_frequency=0.25,
        mean_abs_shap=0.0,
        top_k_importance=0.0,
    )
    plot = plot_type(ShapPlotSpec(top_k=1, n_folds=4, max_display=1))
    figure = plot.draw(rank_features(tied))
    labels = figure.axes[0].get_yticklabels()
    assert [label.get_text().split()[0] for label in labels] == ["locus_a"]


def _bar_widths(axis: Axes) -> list[float]:
    (bars,) = axis.containers
    assert isinstance(bars, BarContainer)
    return [bar.get_width() for bar in bars.patches]
