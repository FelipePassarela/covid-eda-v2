from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import shap
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgba

from covid_tuning.shap_stability.result import ShapStabilityResult
from covid_tuning.shap_stability.visualization import plot_shap_stability


def test_sample_beeswarm_preserves_missing_impacts(
    stability_result: ShapStabilityResult,
) -> None:
    with (
        patch("shap.plots.beeswarm", wraps=shap.plots.beeswarm) as beeswarm,
        plot_shap_stability(stability_result, max_display=2),
    ):
        beeswarm.assert_called_once()
        (explanation,) = beeswarm.call_args.args
        assert explanation.feature_names == ["locus_a", "locus_b", "locus_c"]
        np.testing.assert_allclose(
            explanation.values,
            [[-0.20, np.nan, 0.40], [0.00, 0.12, np.nan], [0.15, -0.04, np.nan]],
        )


def test_sample_beeswarm_orders_features_by_observed_impact(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(stability_result, max_display=3) as figures:
        labels = figures.sample_beeswarm.axes[0].get_yticklabels()
        assert [label.get_text() for label in reversed(labels)] == [
            "locus_c",
            "locus_a",
            "locus_b",
        ]


def test_sample_beeswarm_groups_remaining_features(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(stability_result, max_display=2) as figures:
        labels = [
            label.get_text()
            for label in figures.sample_beeswarm.axes[0].get_yticklabels()
        ]
        assert labels == ["Sum of 2 other features", "locus_c"]


def test_sample_beeswarm_keeps_labels_inside_figure(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(stability_result, max_display=2) as figures:
        figure = figures.sample_beeswarm
        figure.canvas.draw()
        assert all(
            label.get_window_extent().x0 >= figure.bbox.x0
            for label in figure.axes[0].get_yticklabels()
        )


def test_sample_beeswarm_colors_points_by_original_feature_value(
    stability_result: ShapStabilityResult,
) -> None:
    samples = stability_result.per_sample
    single_feature = replace(
        stability_result, per_sample=samples.loc[samples["feature"].eq("locus_a")]
    )
    with plot_shap_stability(single_feature, max_display=1) as figures:
        figure = figures.sample_beeswarm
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

        palette = shap.plots.colors.red_blue
        np.testing.assert_allclose(colors_by_shap_value[-0.20], palette(1.0)[:3])
        np.testing.assert_allclose(colors_by_shap_value[0.15], palette(0.0)[:3])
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
    repeated_zero = replace(stability_result, per_sample=per_sample)

    with plot_shap_stability(repeated_zero, max_display=1) as figures:
        figures.sample_beeswarm.canvas.draw()
        (beeswarm,) = figures.sample_beeswarm.axes
        points = _scatter_points(beeswarm)

        assert len(points) == sample_count
        np.testing.assert_array_equal(points[:, 0], np.zeros(sample_count))
        assert len(np.unique(points[:, 1])) == sample_count
        assert np.max(np.abs(points[:, 1])) < 0.5


def _scatter_points(axis: Axes) -> np.ndarray:
    points = [
        np.asarray(collection.get_offsets(), dtype=float)
        for collection in axis.collections
        if isinstance(collection, PathCollection)
    ]
    return np.concatenate(points)
