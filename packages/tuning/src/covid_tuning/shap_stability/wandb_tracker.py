from wandb import Run

from covid_tuning.common.wand_utils import to_wandb_table

from .result import ShapStabilityResult


class WandBShapStabilityTracker:
    """Record SHAP stability tables in a supplied Weights & Biases run."""

    def __init__(self, run: Run) -> None:
        self._run = run

    def track_result(self, result: ShapStabilityResult) -> None:
        self._run.log(
            {
                "result/shap_stability/per_fold": to_wandb_table(result.per_fold),
                "result/shap_stability/per_feature": to_wandb_table(result.per_feature),
            }
        )
