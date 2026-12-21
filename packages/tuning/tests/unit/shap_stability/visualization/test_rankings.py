from dataclasses import replace

import pytest
from matplotlib.axes import Axes
from matplotlib.container import BarContainer

from covid_tuning.shap_stability.ranking import rank_features
from covid_tuning.shap_stability.result import ShapStabilityResult
from covid_tuning.shap_stability.visualization import plot_shap_stability


def test_rankings_choose_independent_rows_before_display_limit(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(
        stability_result, top_k=1, n_folds=4, max_display=2
    ) as figures:
        (importance,) = figures.importance_ranking.axes
        assert [tick.get_text() for tick in importance.get_yticklabels()] == [
            "locus_c (1/4)",
            "locus_a (3/4)",
        ]
        assert _bar_widths(importance) == pytest.approx([0.4, 0.3])

        selection, top_k, shap = figures.combined_ranking.axes
        assert [tick.get_text() for tick in selection.get_yticklabels()] == [
            "locus_a",
            "locus_c",
        ]
        assert _bar_widths(selection) == [0.75, 0.25]
        assert _bar_widths(top_k) == [0.50, 0.25]
        assert _bar_widths(shap) == pytest.approx([0.3, 0.4])


def test_equal_indicators_use_feature_name_for_display(
    stability_result: ShapStabilityResult,
) -> None:
    tied = stability_result.per_feature.assign(
        selection_frequency=0.5, top_k_frequency=0.25, mean_abs_shap=0.0
    )
    with plot_shap_stability(
        replace(stability_result, per_feature=rank_features(tied)),
        top_k=1,
        n_folds=4,
        max_display=1,
    ) as figures:
        assert (
            figures.importance_ranking.axes[0]
            .get_yticklabels()[0]
            .get_text()
            .startswith("locus_a ")
        )
        assert (
            figures.combined_ranking.axes[0].get_yticklabels()[0].get_text()
            == "locus_a"
        )


def _bar_widths(axis: Axes) -> list[float]:
    (bars,) = axis.containers
    assert isinstance(bars, BarContainer)
    return [bar.get_width() for bar in bars.patches]
