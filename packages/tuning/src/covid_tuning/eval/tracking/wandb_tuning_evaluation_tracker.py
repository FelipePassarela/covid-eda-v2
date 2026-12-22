from typing import Any, Self

import wandb

from covid_common.config_adapter import get_wandb_run_group
from covid_tuning.common.cross_validation import get_cv_fold_counts
from covid_tuning.common.wand_utils import make_serializable, to_wandb_table
from covid_tuning.eval.result import TuningEvaluationResult
from covid_tuning.eval.tuning_evaluation_spec import TuningEvaluationSpec
from covid_tuning.eval.visualization import plot_confusion_matrix
from covid_tuning.search.tracking import WandBTuningTracker


class WandBTuningEvaluationTracker:
    """Track tuning evaluation runs in Weights & Biases."""

    def __init__(self, config: dict[str, Any], run_name: str | None = None) -> None:
        self._run_name = run_name
        self._run: wandb.Run | None = None
        self._config = config

    def __enter__(self) -> Self:
        self._run: wandb.Run = wandb.init(
            project="covid",
            name=self._run_name,
            job_type="tuning-evaluation",
            config=self._config,
            group=get_wandb_run_group(self._config),
        )
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        run = self._run
        self._run = None
        if run is not None:
            run.finish()

    def track_spec(self, spec: TuningEvaluationSpec) -> None:
        WandBTuningTracker.track_spec_for_run(self.run, spec.inner, group="inner")
        n_splits_per_repeat, n_repeats = get_cv_fold_counts(spec.outer_cv)
        self.run.config.update(
            {
                "outer/cv": repr(spec.outer_cv),
                "outer/n_splits": n_splits_per_repeat,
                "outer/n_repeats": n_repeats,
            }
        )

    def track_result(self, result: TuningEvaluationResult) -> None:
        matrix = result.accumulated_confusion_matrix
        self.run.summary.update(
            {
                **{f"result/{name}": count for name, count in matrix.counts().items()},
                "result/mean_test_scores": result.mean_test_scores,
                "result/mean_train_scores": result.mean_train_scores,
                "result/std_test_scores": result.std_test_scores,
                "result/std_train_scores": result.std_train_scores,
                "result/params_per_fold": make_serializable(result.params_per_fold),
            }
        )
        self.run.log(
            {
                "result/outer_cv_report": to_wandb_table(result.cv_report),
                "result/accumulated_confusion_matrix": wandb.Image(
                    plot_confusion_matrix(matrix, normalized=False)
                ),
                "result/normalized_confusion_matrix": wandb.Image(
                    plot_confusion_matrix(matrix, normalized=True)
                ),
            }
        )

    @property
    def run(self) -> wandb.Run:
        """Return the active evaluation run."""
        if self._run is None:
            raise RuntimeError("This class must be used as a context manager.")
        return self._run
