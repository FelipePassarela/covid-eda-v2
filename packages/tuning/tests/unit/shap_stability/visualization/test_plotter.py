from dataclasses import replace
from unittest.mock import patch

import pytest
from matplotlib import pyplot as plt

from covid_tuning.shap_stability.result import ShapStabilityResult
from covid_tuning.shap_stability.visualization import ShapPlotSpec, ShapStabilityPlotter


def test_plotter_shares_frequency_order_and_closes_all_figures(
    stability_result: ShapStabilityResult, existing_figures: set[int]
) -> None:
    plotter = ShapStabilityPlotter(ShapPlotSpec(top_k=1, n_folds=4, max_display=2))
    summary = stability_result.per_feature.assign(
        top_k_frequency=[0.25, 0.5, 0.25], top_k_folds=[1, 2, 1]
    )
    with plotter.plot(replace(stability_result, per_feature=summary)) as figures:
        assert len(set(plt.get_fignums()) - existing_figures) == 6
        for figure in (
            figures.feature_frequencies,
            figures.feature_importance,
            figures.per_fold,
        ):
            labels = figure.axes[0].get_yticklabels()
            assert [label.get_text() for label in labels] == ["locus_b", "locus_a"]
        assert figures.combined_ranking.get_figwidth() == 12
    assert set(plt.get_fignums()) == existing_figures


def test_plotter_closes_partial_figures_if_rendering_fails(
    stability_result: ShapStabilityResult, existing_figures: set[int]
) -> None:
    plotter = ShapStabilityPlotter(ShapPlotSpec(top_k=1, n_folds=4))
    with (
        patch("shap.plots.beeswarm", side_effect=RuntimeError("drawing failed")),
        pytest.raises(RuntimeError, match="drawing failed"),
        plotter.plot(stability_result),
    ):
        pytest.fail("Rendering should have failed before yielding")
    assert set(plt.get_fignums()) == existing_figures
