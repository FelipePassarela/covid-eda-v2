from wandb import Image, Run

from covid_tuning.common.wand_utils import to_wandb_table

from ..result import ShapStabilityResult
from ..visualization import ShapStabilityFigures


class WandBShapStabilityTracker:
    """Record SHAP stability tables and figures in a supplied Weights & Biases run."""

    def __init__(self, run: Run) -> None:
        self._run = run

    def track_result(self, result: ShapStabilityResult) -> None:
        self._run.log(
            {
                "result/shap_stability/per_fold": to_wandb_table(result.per_fold),
                "result/shap_stability/per_feature": to_wandb_table(result.per_feature),
            }
        )

    def track_figures(self, figures: ShapStabilityFigures) -> None:
        self._run.log(
            {
                "result/shap_stability/feature_frequencies": Image(
                    figures.feature_frequencies
                ),
                "result/shap_stability/importance_ranking": Image(
                    figures.importance_ranking
                ),
                "result/shap_stability/combined_ranking": Image(
                    figures.combined_ranking
                ),
                "result/shap_stability/feature_importance": Image(
                    figures.feature_importance
                ),
                "result/shap_stability/fold_heatmap": Image(figures.per_fold),
                "result/shap_stability/sample_beeswarm": Image(figures.sample_beeswarm),
            }
        )
