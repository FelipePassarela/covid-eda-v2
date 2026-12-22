from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_validate
from sklearn.utils.validation import check_is_fitted

from covid_common.data import split_features_and_target
from covid_tuning.eval import TuningEvaluationResult, TuningEvaluationSpec
from covid_tuning.eval.tuning_evaluation import evaluate_tuning
from covid_tuning.eval.tuning_evaluation_spec_factory import (
    tuning_evaluation_spec_from_config,
)


def test_evaluate_tuning_returns_fitted_outer_folds(
    evaluation_spec: TuningEvaluationSpec,
    classification_df: pd.DataFrame,
) -> None:
    X, y = split_features_and_target(classification_df)
    # Replaying predict must reproduce the stratified dummy's original predictions.
    evaluation_spec.inner.pipeline.set_params(clf__random_state=42)
    result = evaluate_tuning(evaluation_spec, tracker=MagicMock(), X=X, y=y)

    _assert_evaluation_result(result, evaluation_spec)
    _assert_outer_fold_results(result, evaluation_spec, X, y)
    _assert_outer_confusion_counts(result, X, y, evaluation_spec.outer_cv.n_repeats)


def _assert_outer_confusion_counts(
    result: TuningEvaluationResult, X: pd.DataFrame, y: pd.Series, repeats: int
) -> None:
    expected = np.zeros((2, 2), dtype=int)
    columns = ["test_tn", "test_fp", "test_fn", "test_tp"]
    counts = result.cv_report[columns].to_numpy()
    for fold, row in zip(result.outer_folds, counts, strict=True):
        actual = y.iloc[fold.test_indices]
        predicted = fold.pipeline.predict(X.iloc[fold.test_indices])
        fold_counts = confusion_matrix(actual, predicted, labels=[0, 1])
        np.testing.assert_array_equal(row, fold_counts.ravel())
        expected += fold_counts

    accumulated = result.accumulated_confusion_matrix.as_array()
    np.testing.assert_array_equal(accumulated, expected)
    assert accumulated.sum() == len(y) * repeats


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
    mcc = scores["test_matthews_corrcoef"]
    assert mcc.between(-1, 1).all()
    assert result.mean_test_scores["test_matthews_corrcoef"] == mcc.mean()
    assert result.std_test_scores["test_matthews_corrcoef"] == mcc.std()
    assert scores["test_roc_auc"].between(0, 1).all()
    assert scores["test_average_precision"].between(0, 1).all()


def test_eval_tune_uses_configured_cv(
    nested_tuning_config: DictConfig, classification_df: pd.DataFrame
) -> None:
    assert "n_fold_repeats" not in nested_tuning_config.search
    spec = tuning_evaluation_spec_from_config(nested_tuning_config)
    X, y = split_features_and_target(classification_df)

    result, validate = _evaluate_with_cross_validation_spy(spec, X, y)

    inner_search, evaluated_X, evaluated_y = validate.call_args.args
    assert evaluated_X is X
    assert evaluated_y is y
    assert inner_search.cv is spec.inner.cv
    assert inner_search.cv.get_n_splits() == 2
    assert validate.call_args.kwargs["cv"] is spec.outer_cv
    assert len(result.cv_report) == 4


def test_eval_tune_uses_configured_parallelism(
    nested_tuning_config: DictConfig, classification_df: pd.DataFrame
) -> None:
    spec = tuning_evaluation_spec_from_config(nested_tuning_config)
    X, y = split_features_and_target(classification_df)

    _, validate = _evaluate_with_cross_validation_spy(spec, X, y)

    inner_search, _, _ = validate.call_args.args
    assert inner_search.n_jobs == 3
    assert validate.call_args.kwargs["n_jobs"] == 1


def test_eval_tune_uses_configured_seed(
    nested_tuning_config: DictConfig, classification_df: pd.DataFrame
) -> None:
    seed = 73
    nested_tuning_config.seed = seed
    spec = tuning_evaluation_spec_from_config(nested_tuning_config)
    inner_spec = spec.inner
    classifier = inner_spec.pipeline.named_steps.classifier
    inner_cv = inner_spec.cv
    outer_cv = spec.outer_cv
    X, y = split_features_and_target(classification_df)

    _, validate = _evaluate_with_cross_validation_spy(spec, X, y)

    inner_search, _, _ = validate.call_args.args
    assert classifier.random_state == seed
    assert inner_cv.random_state == seed
    assert outer_cv.random_state == seed
    assert inner_search.random_state == seed


def _evaluate_with_cross_validation_spy(
    spec: TuningEvaluationSpec, X: pd.DataFrame, y: pd.Series
) -> tuple[TuningEvaluationResult, Mock]:
    with patch(
        "covid_tuning.eval.tuning_evaluation.cross_validate", wraps=cross_validate
    ) as validate:
        result = evaluate_tuning(spec, tracker=MagicMock(), X=X, y=y)

    validate.assert_called_once()
    return result, validate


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
