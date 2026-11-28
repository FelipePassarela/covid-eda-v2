from unittest.mock import Mock

import pytest
from matplotlib import pyplot as plt
from wandb import Image, Run

from covid_tuning.shap_stability.result import ShapStabilityResult
from covid_tuning.shap_stability.wandb_tracker import WandBShapStabilityTracker


def test_shap_stability_tracker_logs_tables_and_images_to_the_supplied_run(
    stability_result: ShapStabilityResult, existing_figures: set[int]
) -> None:
    run = Mock(spec=Run)

    WandBShapStabilityTracker(run).track_result(stability_result)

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
    assert isinstance(logged_result["result/shap_stability/feature_frequencies"], Image)
    assert isinstance(logged_result["result/shap_stability/feature_importance"], Image)
    assert isinstance(logged_result["result/shap_stability/fold_heatmap"], Image)
    assert isinstance(logged_result["result/shap_stability/sample_beeswarm"], Image)
    assert set(plt.get_fignums()) == existing_figures
    run.finish.assert_not_called()


def test_shap_stability_tracker_closes_figures_when_logging_fails(
    stability_result: ShapStabilityResult, existing_figures: set[int]
) -> None:
    run = Mock(spec=Run)
    run.log.side_effect = RuntimeError("logging failed")

    with pytest.raises(RuntimeError, match="logging failed"):
        WandBShapStabilityTracker(run).track_result(stability_result)

    assert set(plt.get_fignums()) == existing_figures
