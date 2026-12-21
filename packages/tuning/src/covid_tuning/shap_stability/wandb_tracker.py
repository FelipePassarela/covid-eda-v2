from wandb import Image, Run

from covid_tuning.common.wand_utils import to_wandb_table

from .result import ShapStabilityResult
from .visualization import ShapStabilityPlotter


class WandBShapStabilityTracker:
    """Record SHAP stability tables and figures in a supplied Weights & Biases run."""

    def __init__(self, run: Run, *, plotter: ShapStabilityPlotter) -> None:
        self._run = run
        self._plotter = plotter

    def track_result(self, result: ShapStabilityResult) -> None:
        with self._plotter.plot(result) as figures:
            self._run.log(
                {
                    "result/shap_stability/per_fold": to_wandb_table(result.per_fold),
                    "result/shap_stability/per_feature": to_wandb_table(
                        result.per_feature
                    ),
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
                    "result/shap_stability/sample_beeswarm": Image(
                        figures.sample_beeswarm
                    ),
                }
            )
