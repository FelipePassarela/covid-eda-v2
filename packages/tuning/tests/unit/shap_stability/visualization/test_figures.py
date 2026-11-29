from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import shap
from matplotlib.axes import Axes
from matplotlib.collections import (
    LineCollection,
    PathCollection,
    PolyCollection,
    QuadMesh,
)
from matplotlib.colors import to_rgba
from matplotlib.container import BarContainer

from covid_tuning.shap_stability.result import ShapStabilityResult
from covid_tuning.shap_stability.visualization import plot_shap_stability


def test_feature_frequencies_show_selection_and_top_k_in_a_standalone_figure(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(stability_result, max_display=3) as figures:
        (frequency,) = figures.feature_frequencies.axes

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


def test_feature_importance_shows_observations_in_a_standalone_figure(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(stability_result, max_display=3) as figures:
        (importance,) = figures.feature_importance.axes

        assert [label.get_text() for label in importance.get_yticklabels()] == [
            "locus_c",
            "locus_a",
            "locus_b",
        ]
        assert not any(
            isinstance(item, PathCollection) for item in importance.collections
        )
        ticks = _observation_ticks(importance)
        assert len(ticks) == 3
        np.testing.assert_allclose(ticks[ticks[:, 1] == 0, 0], [0.40])
        np.testing.assert_allclose(np.sort(ticks[ticks[:, 1] == 2, 0]), [0.02, 0.20])

        violins = [
            item for item in importance.collections if isinstance(item, PolyCollection)
        ]
        assert len(violins) == 1
        violin_path = violins[0].get_paths()[0]
        violin_x = np.asarray(violin_path.vertices, dtype=float)[:, 0]
        np.testing.assert_allclose([violin_x.min(), violin_x.max()], [0.0, 0.60])


def test_feature_importance_limits_display_to_the_highest_mean_abs_shap(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(stability_result, max_display=2) as figures:
        (importance,) = figures.feature_importance.axes

        assert [label.get_text() for label in importance.get_yticklabels()] == [
            "locus_c",
            "locus_a",
        ]


def test_feature_violin_shows_whiskers_quartiles_and_median(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(stability_result, max_display=2) as figures:
        (importance,) = figures.feature_importance.axes
        whiskers, quartile_box, median = importance.lines

        np.testing.assert_allclose(
            np.asarray(whiskers.get_xdata(), dtype=float), [0, 0.60]
        )
        np.testing.assert_allclose(
            np.asarray(quartile_box.get_xdata(), dtype=float), [0.15, 0.45]
        )
        np.testing.assert_allclose(np.asarray(median.get_xdata(), dtype=float), [0.30])
        assert quartile_box.get_linewidth() >= 7.0
        assert quartile_box.get_linewidth() > whiskers.get_linewidth()
        assert median.get_marker() == "|"


def test_feature_violin_uses_deep_blue_on_a_white_grid(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(stability_result, max_display=2) as figures:
        (importance,) = figures.feature_importance.axes
        violin = next(
            item for item in importance.collections if isinstance(item, PolyCollection)
        )
        _, quartile_box, _ = importance.lines

        fill = np.asarray(violin.get_facecolor(), dtype=float)[0]
        outline = np.asarray(violin.get_edgecolor(), dtype=float)[0]
        np.testing.assert_allclose(fill, to_rgba("#5875a4"), atol=0.5 / 255)
        assert outline[0] == outline[1] == outline[2] < min(fill[:3])
        np.testing.assert_allclose(outline, to_rgba(quartile_box.get_color()))

        assert importance.get_facecolor() == to_rgba("white")
        assert all(spine.get_visible() for spine in importance.spines.values())
        assert all(line.get_visible() for line in importance.get_xgridlines())
        assert not any(line.get_visible() for line in importance.get_ygridlines())


def test_feature_importance_shows_ticks_for_constant_observations(
    stability_result: ShapStabilityResult,
) -> None:
    constant_importance = 0.20
    constant_folds = stability_result.per_fold.assign(mean_abs_shap=constant_importance)
    constant_features = stability_result.per_feature.assign(
        mean_abs_shap=constant_importance
    )
    constant_result = replace(
        stability_result, per_fold=constant_folds, per_feature=constant_features
    )

    with plot_shap_stability(constant_result, max_display=3) as figures:
        (importance,) = figures.feature_importance.axes
        assert [label.get_text() for label in importance.get_yticklabels()] == [
            "locus_a",
            "locus_b",
            "locus_c",
        ]
        assert importance.yaxis_inverted()
        assert not any(
            isinstance(item, (PathCollection, PolyCollection))
            for item in importance.collections
        )
        ticks = _observation_ticks(importance)
        np.testing.assert_allclose(ticks[:, 0], constant_importance)
        np.testing.assert_allclose(np.sort(ticks[:, 1]), [0, 1, 2])


def _observation_ticks(axis: Axes) -> np.ndarray:
    ticks = next(item for item in axis.collections if isinstance(item, LineCollection))
    segments = np.asarray(ticks.get_segments(), dtype=float)
    return segments.mean(axis=1)


def test_sample_beeswarm_delegates_order_and_grouping_to_shap(
    stability_result: ShapStabilityResult,
) -> None:
    with (
        patch("shap.plots.beeswarm", wraps=shap.plots.beeswarm) as beeswarm,
        plot_shap_stability(stability_result, max_display=2) as figures,
    ):
        beeswarm.assert_called_once()
        (explanation,) = beeswarm.call_args.args
        assert beeswarm.call_args.kwargs == {"show": False, "max_display": 2}
        assert explanation.feature_names == ["locus_a", "locus_b", "locus_c"]
        np.testing.assert_allclose(
            explanation.values,
            [[-0.20, np.nan, 0.40], [0.00, 0.12, np.nan], [0.15, -0.04, np.nan]],
        )
        labels = [
            label.get_text()
            for label in figures.sample_beeswarm.axes[0].get_yticklabels()
        ]
        assert "Sum of 2 other features" in labels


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


def test_fold_heatmap_keeps_all_folds_and_separates_absence_from_zero(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(stability_result, max_display=2) as figures:
        heatmap = figures.per_fold.axes[0]

        assert [label.get_text() for label in heatmap.get_yticklabels()] == [
            "locus_a",
            "locus_b",
        ]
        assert [label.get_text() for label in heatmap.get_xticklabels()] == [
            "R1 F1",
            "R1 F2",
            "R2 F1",
            "R2 F2",
        ]
        cells = next(item for item in heatmap.collections if isinstance(item, QuadMesh))
        cell_values = cells.get_array()
        assert isinstance(cell_values, np.ma.MaskedArray)
        missing_cells = np.ma.getmaskarray(cell_values)
        np.testing.assert_array_equal(
            missing_cells, [[False, False, True, False], [False, False, True, True]]
        )
        assert cell_values[0, 1] == 0.0

        top_k_markers = next(
            item for item in heatmap.collections if isinstance(item, PathCollection)
        )
        marker_positions = np.asarray(top_k_markers.get_offsets(), dtype=float)
        np.testing.assert_array_equal(
            marker_positions, [[0.5, 0.5], [3.5, 0.5], [1.5, 1.5]]
        )
