"""Estimate tuning performance on unseen data via nested cross-validation."""

from functools import partial
from typing import Any

import pandas as pd
from loguru import logger
from optuna_integration import OptunaSearchCV
from sklearn.metrics import get_scorer
from sklearn.model_selection import cross_validate

from covid_tuning.common.cross_validation import get_cv_fold_counts
from covid_tuning.eval.result import ConfusionMatrix, TuningEvaluationResult
from covid_tuning.eval.tracking import TuningEvaluationTracker
from covid_tuning.eval.tuning_evaluation_spec import TuningEvaluationSpec
from covid_tuning.search.tuning import build_optuna_search


def evaluate_tuning(
    spec: TuningEvaluationSpec,
    tracker: TuningEvaluationTracker,
    *,
    X: pd.DataFrame,
    y: pd.Series,
) -> TuningEvaluationResult:
    """Evaluate and track a tuning procedure across held-out outer folds.

    Each outer fold runs its own inner hyperparameter search. The result
    contains scores, per-fold parameters, and the fitted pipelines and indices.
    """
    tracker.track_spec(spec)
    result = _evaluate_tuning(X, y, spec)
    tracker.track_result(result)
    return result


def _evaluate_tuning(
    X: pd.DataFrame, y: pd.Series, spec: TuningEvaluationSpec
) -> TuningEvaluationResult:
    """Estimate the configured tuning procedure's generalization performance."""
    cv_results = _run_nested_cv(X, y, spec)
    splits_per_repeat, _ = get_cv_fold_counts(spec.outer_cv)
    return TuningEvaluationResult.from_cross_validate(
        cv_results, splits_per_repeat=splits_per_repeat
    )


def _run_nested_cv(
    X: pd.DataFrame,
    y: pd.Series,
    spec: TuningEvaluationSpec,
) -> dict[str, Any]:
    inner_search = build_optuna_search(spec.inner)
    scorer = partial(_score_best_estimator, scoring=spec.inner.scoring)
    logger.info(
        "Evaluating tuning via nested cross-validation with {} outer evaluation "
        "splits and {} inner tuning splits",
        spec.outer_cv.get_n_splits(),
        spec.inner.cv.get_n_splits(),
    )
    return cross_validate(
        inner_search,
        X,
        y,
        cv=spec.outer_cv,
        scoring=scorer,
        return_estimator=True,
        # The scikit-learn stub omits this supported option.
        return_indices=True,  # pyrefly: ignore[unexpected-keyword]
        n_jobs=spec.n_outer_jobs,
        verbose=3,
        error_score="raise",
    )


def _score_best_estimator(
    search: OptunaSearchCV, X_test: pd.DataFrame, y_test: pd.Series, scoring: list[str]
) -> dict[str, float]:
    # OptunaSearchCV exposes decision_function even when its pipeline does
    # not. Score the fitted pipeline so sklearn selects a supported method.
    estimator = search.best_estimator_
    scores = {
        metric: get_scorer(metric)(estimator, X_test, y_test) for metric in scoring
    }
    matrix = ConfusionMatrix.from_predictions(y_test, estimator.predict(X_test))
    return {**scores, **matrix.counts()}
