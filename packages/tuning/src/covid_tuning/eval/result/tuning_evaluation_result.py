from dataclasses import dataclass
from typing import Any, Self

import pandas as pd

from covid_tuning.eval.result.confusion_matrix import ConfusionMatrix
from covid_tuning.eval.result.outer_cv_report import OuterCVReport
from covid_tuning.eval.result.outer_fold_result import (
    OuterFoldResult,
    collect_outer_folds,
)


@dataclass(frozen=True)
class TuningEvaluationResult:
    """Collect nested-CV scores, per-fold parameters, and fitted outer folds."""

    mean_test_scores: dict[str, float]
    mean_train_scores: dict[str, float]
    std_test_scores: dict[str, float]
    std_train_scores: dict[str, float]
    params_per_fold: list[dict[str, Any]]
    cv_report: pd.DataFrame
    accumulated_confusion_matrix: ConfusionMatrix
    outer_folds: tuple[OuterFoldResult, ...] = ()

    @classmethod
    def from_cross_validate(
        cls, cv_results: dict[str, Any], *, splits_per_repeat: int
    ) -> Self:
        nested_scores = cv_results.copy()
        indices = nested_scores.pop("indices")
        fitted_pipelines = (
            search.best_estimator_ for search in nested_scores["estimator"]
        )
        outer_folds = collect_outer_folds(
            fitted_pipelines,
            indices["train"],
            indices["test"],
            splits_per_repeat=splits_per_repeat,
        )

        outer_cv_report = OuterCVReport(nested_scores)
        return cls(
            mean_test_scores=outer_cv_report.mean_test_scores(),
            mean_train_scores=outer_cv_report.mean_train_scores(),
            std_test_scores=outer_cv_report.std_test_scores(),
            std_train_scores=outer_cv_report.std_train_scores(),
            params_per_fold=outer_cv_report.params_per_fold(),
            cv_report=outer_cv_report.to_dataframe(),
            accumulated_confusion_matrix=outer_cv_report.accumulated_confusion_matrix(),
            outer_folds=outer_folds,
        )
