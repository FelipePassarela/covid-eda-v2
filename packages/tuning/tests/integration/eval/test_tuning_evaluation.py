from unittest.mock import MagicMock

import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from covid_common.data import split_features_and_target
from covid_tuning.eval import TuningEvaluationResult, TuningEvaluationSpec
from covid_tuning.eval.tuning_evaluation import evaluate_tuning


def test_evaluate_tuning_returns_fitted_outer_folds(
    evaluation_spec: TuningEvaluationSpec,
    classification_df: pd.DataFrame,
) -> None:
    X, y = split_features_and_target(classification_df)
    result = evaluate_tuning(evaluation_spec, tracker=MagicMock(), X=X, y=y)

    _assert_evaluation_result(result, evaluation_spec)
    _assert_outer_fold_results(result, evaluation_spec, X, y)


def test_evaluate_tuning_computes_metrics_with_proba_or_decision_function(
    evaluation_scoring_spec: TuningEvaluationSpec,
    classification_df: pd.DataFrame,
) -> None:
    X, y = split_features_and_target(classification_df)
    result = evaluate_tuning(evaluation_scoring_spec, tracker=MagicMock(), X=X, y=y)

    _assert_evaluation_result(result, evaluation_scoring_spec)
    scores = result.cv_report.filter(like="test_")
    assert np.isfinite(scores.to_numpy()).all()
    assert np.isfinite(list(result.mean_test_scores.values())).all()
    assert scores["test_roc_auc"].between(0, 1).all()
    assert scores["test_average_precision"].between(0, 1).all()


def _assert_evaluation_result(
    result: TuningEvaluationResult, spec: TuningEvaluationSpec
) -> None:
    assert result.mean_test_scores
    assert result.std_test_scores
    assert set(result.mean_test_scores) == {f"test_{s}" for s in spec.inner.scoring}
    assert set(result.std_test_scores) == {f"test_{s}" for s in spec.inner.scoring}

    assert len(result.params_per_fold) == spec.outer_cv.get_n_splits()
    assert not result.cv_report.empty
    assert len(result.cv_report) == len(result.params_per_fold)


def _assert_outer_fold_results(
    result: TuningEvaluationResult,
    spec: TuningEvaluationSpec,
    X: pd.DataFrame,
    y: pd.Series,
) -> None:
    expected_fold_ids = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]
    actual_fold_ids = [(fold.repeat, fold.fold) for fold in result.outer_folds]
    assert actual_fold_ids == expected_fold_ids
    pipeline_ids = {id(fold.pipeline) for fold in result.outer_folds}
    assert len(pipeline_ids) == len(expected_fold_ids)

    expected_splits = spec.outer_cv.split(X, y)
    fold_results = zip(
        result.outer_folds, expected_splits, result.params_per_fold, strict=True
    )
    for fold, (expected_train, expected_test), best_params in fold_results:
        np.testing.assert_array_equal(fold.train_indices, expected_train)
        np.testing.assert_array_equal(fold.test_indices, expected_test)
        check_is_fitted(fold.pipeline)

        pipeline_params = fold.pipeline.get_params()
        tuned_params = {name: pipeline_params[name] for name in best_params}
        assert tuned_params == best_params

    assert "indices" not in result.cv_report.columns
    assert "estimator" not in result.cv_report.columns
