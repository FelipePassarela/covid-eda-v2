import numpy as np
from matplotlib.container import BarContainer
from matplotlib.figure import Figure

from covid_tuning.shap_stability.result import ShapStabilityResult
from covid_tuning.shap_stability.visualization import ShapPlotSpec
from covid_tuning.shap_stability.visualization.plots.feature_frequencies import (
    FeatureFrequenciesPlot,
)


def test_feature_frequencies_show_selection_and_top_k_in_a_standalone_figure(
    stability_result: ShapStabilityResult,
    figure: Figure,
) -> None:
    features = stability_result.per_feature.sort_values("feature")
    plot = FeatureFrequenciesPlot(ShapPlotSpec(top_k=1, n_folds=4))
    plot.draw(figure, features)

    (frequency,) = figure.axes

    assert [label.get_text() for label in frequency.get_yticklabels()] == [
        "locus_a",
        "locus_b",
        "locus_c",
    ]
    selection_bars, top_k_bars = frequency.containers
    assert isinstance(selection_bars, BarContainer)
    assert isinstance(top_k_bars, BarContainer)
    selection_widths = [bar.get_width() for bar in selection_bars.patches]
    top_k_widths = [bar.get_width() for bar in top_k_bars.patches]
    np.testing.assert_allclose(selection_widths, [0.75, 0.50, 0.25])
    np.testing.assert_allclose(top_k_widths, [0.50, 0.25, 0.25])
    assert frequency.get_xlim() == (0.0, 1.0)
    legend = figure.legends[0]
    assert [label.get_text() for label in legend.texts] == ["Selected", "Top-1"]
    assert sorted(label.get_text() for label in frequency.texts) == [
        "25%",
        "25%",
        "25%",
        "50%",
        "50%",
        "75%",
    ]
