import pytest
from matplotlib.axes import Axes
from matplotlib.container import BarContainer
from matplotlib.figure import Figure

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
    figure: Figure,
) -> None:
    plot = ImportanceRankingPlot(ShapPlotSpec(top_k=1, n_folds=4, max_display=2))
    plot.draw(figure, stability_result.per_feature)
    (importance,) = figure.axes
    assert [tick.get_text() for tick in importance.get_yticklabels()] == [
        "locus_c (1/4)",
        "locus_a (3/4)",
    ]
    assert _bar_widths(importance) == pytest.approx([0.4, 0.3])


def test_combined_ranking_aligns_all_panels_by_mean_rank(
    stability_result: ShapStabilityResult,
    figure: Figure,
) -> None:
    plot = CombinedRankingPlot(ShapPlotSpec(top_k=1, n_folds=4, max_display=2))
    plot.draw(figure, stability_result.per_feature)
    selection, top_k, shap = figure.axes
    assert [tick.get_text() for tick in selection.get_yticklabels()] == [
        "locus_a",
        "locus_c",
    ]
    assert _bar_widths(selection) == [0.75, 0.25]
    assert _bar_widths(top_k) == [0.50, 0.25]
    assert _bar_widths(shap) == pytest.approx([0.3, 0.4])


@pytest.mark.parametrize("plot_type", [ImportanceRankingPlot, CombinedRankingPlot])
def test_equal_indicators_use_feature_name_for_display(
    stability_result: ShapStabilityResult,
    figure: Figure,
    plot_type: type[ImportanceRankingPlot] | type[CombinedRankingPlot],
) -> None:
    tied = stability_result.per_feature.assign(
        selection_frequency=0.5, top_k_frequency=0.25, mean_abs_shap=0.0
    )
    plot = plot_type(ShapPlotSpec(top_k=1, n_folds=4, max_display=1))
    plot.draw(figure, rank_features(tied))
    labels = figure.axes[0].get_yticklabels()
    assert [label.get_text().split()[0] for label in labels] == ["locus_a"]


def _bar_widths(axis: Axes) -> list[float]:
    (bars,) = axis.containers
    assert isinstance(bars, BarContainer)
    return [bar.get_width() for bar in bars.patches]
