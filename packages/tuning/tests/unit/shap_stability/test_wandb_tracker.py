from unittest.mock import Mock

import pytest
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from wandb import Image, Run

from covid_tuning.shap_stability.result import ShapStabilityResult
from covid_tuning.shap_stability.tracking import WandBShapStabilityTracker
from covid_tuning.shap_stability.visualization import ShapStabilityFigures


@pytest.fixture
def figures() -> ShapStabilityFigures:
    return ShapStabilityFigures(
        feature_frequencies=Figure(),
        importance_ranking=Figure(),
        combined_ranking=Figure(),
        feature_importance=Figure(),
        per_fold=Figure(),
        sample_beeswarm=Figure(),
    )


def test_shap_stability_tracker_logs_result_tables(
    stability_result: ShapStabilityResult,
) -> None:
    run = Mock(spec=Run)

    tracker = WandBShapStabilityTracker(run)
    tracker.track_result(stability_result)

    run.log.assert_called_once()
    logged_result = run.log.call_args.args[0]
    fold_table = logged_result["result/shap_stability/per_fold"]
    feature_table = logged_result["result/shap_stability/per_feature"]
    assert fold_table.get_column("mean_abs_shap") == [
        0.40,
        0.02,
        0.00,
        0.30,
        0.20,
        0.60,
    ]
    assert feature_table.get_column("selection_frequency") == [0.25, 0.50, 0.75]
    assert feature_table.get_column("selection_rank") == [3, 2, 1]
    assert feature_table.get_column("top_k_rank") == [2.5, 2.5, 1]
    assert feature_table.get_column("importance_rank") == [1, 3, 2]
    assert feature_table.get_column("top_k_importance") == pytest.approx(
        [0.40 / 4, 0.02 / 4, (0.30 + 0.60) / 4]
    )
    run.finish.assert_not_called()


def test_shap_stability_tracker_logs_figures(
    figures: ShapStabilityFigures,
    existing_figures: set[int],
) -> None:
    run = Mock(spec=Run)
    tracker = WandBShapStabilityTracker(run)

    tracker.track_figures(figures)

    run.log.assert_called_once()
    logged_result = run.log.call_args.args[0]
    assert isinstance(logged_result["result/shap_stability/importance_ranking"], Image)
    assert isinstance(logged_result["result/shap_stability/combined_ranking"], Image)
    assert isinstance(logged_result["result/shap_stability/feature_frequencies"], Image)
    assert isinstance(logged_result["result/shap_stability/feature_importance"], Image)
    assert isinstance(logged_result["result/shap_stability/fold_heatmap"], Image)
    assert isinstance(logged_result["result/shap_stability/sample_beeswarm"], Image)
    assert set(plt.get_fignums()) == existing_figures
    run.finish.assert_not_called()


def test_shap_stability_tracker_leaves_pyplot_untouched_when_logging_fails(
    figures: ShapStabilityFigures,
    existing_figures: set[int],
) -> None:
    run = Mock(spec=Run)
    run.log.side_effect = RuntimeError("logging failed")
    tracker = WandBShapStabilityTracker(run)

    with pytest.raises(RuntimeError, match="logging failed"):
        tracker.track_figures(figures)

    assert set(plt.get_fignums()) == existing_figures
