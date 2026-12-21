from dataclasses import replace

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.colors import to_rgba

from covid_tuning.shap_stability.result import ShapStabilityResult
from covid_tuning.shap_stability.visualization import plot_shap_stability


def test_feature_importance_shows_observations_in_frequency_order(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(
        stability_result, top_k=1, n_folds=4, max_display=3
    ) as figures:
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


def test_feature_importance_limits_display_to_the_highest_top_k_frequencies(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(
        stability_result, top_k=1, n_folds=4, max_display=2
    ) as figures:
        (importance,) = figures.feature_importance.axes

        assert [label.get_text() for label in importance.get_yticklabels()] == [
            "locus_a",
            "locus_b",
        ]


def test_feature_violin_shows_whiskers_quartiles_and_median(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(
        stability_result, top_k=1, n_folds=4, max_display=2
    ) as figures:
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
    with plot_shap_stability(
        stability_result, top_k=1, n_folds=4, max_display=2
    ) as figures:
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

    with plot_shap_stability(
        constant_result, top_k=1, n_folds=4, max_display=3
    ) as figures:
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
