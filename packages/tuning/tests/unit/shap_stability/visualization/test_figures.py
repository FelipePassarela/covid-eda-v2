from dataclasses import replace

import numpy as np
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
            "locus_a",
            "locus_b",
            "locus_c",
        ]
        assert not any(
            isinstance(item, PathCollection) for item in importance.collections
        )
        ticks = _observation_ticks(importance)
        assert len(ticks) == 3
        np.testing.assert_allclose(np.sort(ticks[ticks[:, 1] == 1, 0]), [0.02, 0.20])
        np.testing.assert_allclose(ticks[ticks[:, 1] == 2, 0], [0.40])

        violins = [
            item for item in importance.collections if isinstance(item, PolyCollection)
        ]
        assert len(violins) == 1
        violin_path = violins[0].get_paths()[0]
        violin_x = np.asarray(violin_path.vertices, dtype=float)[:, 0]
        np.testing.assert_allclose([violin_x.min(), violin_x.max()], [0.0, 0.60])


def test_feature_violin_shows_whiskers_quartiles_and_median(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(stability_result, max_display=1) as figures:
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
    with plot_shap_stability(stability_result, max_display=1) as figures:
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
    constant_result = replace(stability_result, per_fold=constant_folds)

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
