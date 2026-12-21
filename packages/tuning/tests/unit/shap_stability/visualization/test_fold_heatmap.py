import numpy as np
from matplotlib.collections import PathCollection, QuadMesh

from covid_tuning.shap_stability.result import ShapStabilityResult
from covid_tuning.shap_stability.visualization import plot_shap_stability


def test_fold_heatmap_keeps_all_folds_and_separates_absence_from_zero(
    stability_result: ShapStabilityResult,
) -> None:
    with plot_shap_stability(
        stability_result, top_k=1, n_folds=4, max_display=2
    ) as figures:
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
