from unittest.mock import Mock

import pandas as pd
from wandb import Run

from covid_tuning.shap_stability.result import ShapStabilityResult
from covid_tuning.shap_stability.wandb_tracker import WandBShapStabilityTracker


def test_shap_stability_tracker_logs_both_tables_to_the_supplied_run() -> None:
    run = Mock(spec=Run)
    result = ShapStabilityResult(
        per_fold=pd.DataFrame({"feature": ["feature_1"], "mean_abs_shap": [0.4]}),
        per_feature=pd.DataFrame(
            {"feature": ["feature_1"], "selection_frequency": [1.0]}
        ),
    )

    WandBShapStabilityTracker(run).track_result(result)

    run.log.assert_called_once()
    logged_tables = run.log.call_args.args[0]
    fold_table = logged_tables["result/shap_stability/per_fold"]
    feature_table = logged_tables["result/shap_stability/per_feature"]
    assert fold_table.get_column("mean_abs_shap") == [0.4]
    assert feature_table.get_column("selection_frequency") == [1.0]
    run.finish.assert_not_called()
