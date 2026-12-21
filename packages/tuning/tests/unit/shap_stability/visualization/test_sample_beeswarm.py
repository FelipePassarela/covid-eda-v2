from unittest.mock import patch

import numpy as np
import pandas as pd
import shap
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgba
from shap.plots.colors import red_blue

from covid_tuning.shap_stability.result import ShapStabilityResult
from covid_tuning.shap_stability.visualization import ShapPlotSpec
from covid_tuning.shap_stability.visualization.plots.sample_beeswarm import (
    SampleBeeswarmPlot,
)


def test_empty_sample_beeswarm_returns_an_exportable_blank_figure(
    stability_result: ShapStabilityResult,
) -> None:
    plot = SampleBeeswarmPlot(ShapPlotSpec(top_k=1, n_folds=4))
    empty_samples = stability_result.per_sample.iloc[:0]

    figure = plot.draw(empty_samples, stability_result.per_feature)

    assert figure.axes == []
    figure.canvas.draw()


def test_sample_beeswarm_aligns_shap_and_feature_values_in_frequency_order(
    stability_result: ShapStabilityResult,
) -> None:
    per_feature = stability_result.per_feature.assign(
        top_k_folds=[1, 2, 1], top_k_frequency=[0.25, 0.50, 0.25]
    )
    plot = SampleBeeswarmPlot(ShapPlotSpec(top_k=1, n_folds=4, max_display=2))

    with patch("shap.plots.beeswarm", wraps=shap.plots.beeswarm) as beeswarm:
        plot.draw(stability_result.per_sample, per_feature)
        beeswarm.assert_called_once()
        (explanation,) = beeswarm.call_args.args
        assert explanation.feature_names == [
            "locus_b (Top K 2/4 · Selected 2/4)",
            "locus_a (Top K 1/4 · Selected 3/4)",
            "locus_c (Top K 1/4 · Selected 1/4)",
        ]
        np.testing.assert_allclose(
            explanation.values,
            [[np.nan, -0.20, 0.40], [0.12, 0.00, np.nan], [-0.04, 0.15, np.nan]],
        )
        np.testing.assert_allclose(
            explanation.data,
            [[np.nan, 15.0, 0.0], [10.0, np.nan, np.nan], [3.0, 2.0, np.nan]],
        )


def test_sample_beeswarm_prefers_recurring_top_k_features_over_a_larger_peak(
    stability_result: ShapStabilityResult,
) -> None:
    plot = SampleBeeswarmPlot(ShapPlotSpec(top_k=1, n_folds=4, max_display=3))
    figure = plot.draw(stability_result.per_sample, stability_result.per_feature)

    axis = figure.axes[0]
    assert _feature_labels_top_to_bottom(axis) == [
        "locus_a (Top K 2/4 · Selected 3/4)",
        "locus_b (Top K 1/4 · Selected 2/4)",
        "locus_c (Top K 1/4 · Selected 1/4)",
    ]


def test_sample_beeswarm_breaks_frequency_ties_by_selection_then_name(
    stability_result: ShapStabilityResult,
) -> None:
    per_feature = stability_result.per_feature.assign(
        top_k_folds=1,
        top_k_frequency=0.25,
        selected_folds=[2, 1, 2],
        selection_frequency=[0.50, 0.25, 0.50],
    )

    plot = SampleBeeswarmPlot(ShapPlotSpec(top_k=1, n_folds=4))
    for summary in (per_feature, per_feature.iloc[::-1]):
        figure = plot.draw(stability_result.per_sample, summary)
        axis = figure.axes[0]
        assert _feature_labels_top_to_bottom(axis) == [
            "locus_a (Top K 1/4 · Selected 2/4)",
            "locus_c (Top K 1/4 · Selected 2/4)",
            "locus_b (Top K 1/4 · Selected 1/4)",
        ]


def test_sample_beeswarm_groups_remaining_features(
    stability_result: ShapStabilityResult,
) -> None:
    plot = SampleBeeswarmPlot(ShapPlotSpec(top_k=1, n_folds=4, max_display=2))
    figure = plot.draw(stability_result.per_sample, stability_result.per_feature)

    axis = figure.axes[0]
    assert _feature_labels_top_to_bottom(axis) == [
        "locus_a (Top K 2/4 · Selected 3/4)",
        "Sum of 2 other features",
    ]


def test_sample_beeswarm_keeps_labels_inside_figure(
    stability_result: ShapStabilityResult,
) -> None:
    plot = SampleBeeswarmPlot(ShapPlotSpec(top_k=1, n_folds=4, max_display=2))
    figure = plot.draw(stability_result.per_sample, stability_result.per_feature)

    figure.canvas.draw()
    assert all(
        label.get_window_extent().x0 >= figure.bbox.x0
        for label in figure.axes[0].get_yticklabels()
    )


def test_sample_beeswarm_colors_points_by_original_feature_value(
    stability_result: ShapStabilityResult,
) -> None:
    samples = stability_result.per_sample
    single_feature = samples.loc[samples["feature"].eq("locus_a")]
    plot = SampleBeeswarmPlot(ShapPlotSpec(top_k=1, n_folds=4, max_display=1))
    figure = plot.draw(single_feature, stability_result.per_feature)

    figure.canvas.draw()
    assert len(figure.axes) == 2
    beeswarm, colorbar = figure.axes

    colors_by_shap_value = {}
    for collection in beeswarm.collections:
        if isinstance(collection, PathCollection):
            offsets = np.asarray(collection.get_offsets(), dtype=float)
            colors = np.asarray(collection.get_facecolor(), dtype=float)
            for (shap_value, _), color in zip(offsets, colors, strict=True):
                colors_by_shap_value[shap_value] = color[:3]

    np.testing.assert_allclose(colors_by_shap_value[-0.20], red_blue(1.0)[:3])
    np.testing.assert_allclose(colors_by_shap_value[0.15], red_blue(0.0)[:3])
    np.testing.assert_allclose(colors_by_shap_value[0.00], to_rgba("#777777")[:3])
    assert [tick.get_text() for tick in colorbar.get_yticklabels()] == [
        "Low",
        "High",
    ]
    assert colorbar.get_ylabel() == "Feature value"


def test_sample_beeswarm_keeps_coincident_samples_within_their_feature_row(
    stability_result: ShapStabilityResult,
) -> None:
    sample_count = 249
    per_sample = pd.DataFrame(
        {
            "sample_position": np.arange(sample_count),
            "feature": "locus_a",
            "mean_shap": 0.0,
            "n_explanations": 1,
        }
    )

    plot = SampleBeeswarmPlot(ShapPlotSpec(top_k=1, n_folds=4, max_display=1))
    figure = plot.draw(per_sample, stability_result.per_feature)

    figure.canvas.draw()
    (beeswarm,) = figure.axes
    points = _scatter_points(beeswarm)

    assert len(points) == sample_count
    np.testing.assert_array_equal(points[:, 0], np.zeros(sample_count))
    assert len(np.unique(points[:, 1])) == sample_count
    assert np.max(np.abs(points[:, 1])) < 0.5


def _feature_labels_top_to_bottom(axis: Axes) -> list[str]:
    return [label.get_text() for label in reversed(axis.get_yticklabels())]


def _scatter_points(axis: Axes) -> np.ndarray:
    points = [
        np.asarray(collection.get_offsets(), dtype=float)
        for collection in axis.collections
        if isinstance(collection, PathCollection)
    ]
    return np.concatenate(points)
