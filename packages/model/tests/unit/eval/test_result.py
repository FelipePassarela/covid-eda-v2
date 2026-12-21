import math

import numpy as np
import pandas as pd
import pytest

from covid_model.eval.result import EvaluationResult


def test_from_predictions_computes_metrics() -> None:
    y_true = pd.Series([0, 0, 0, 0, 1, 1])
    y_pred = pd.Series([0, 1, 1, 1, 0, 1])
    y_score = pd.Series([0.1, 0.4, 0.6, 0.7, 0.3, 0.8])

    result = EvaluationResult.from_predictions(y_true, y_pred, y_score)

    assert result.balanced_accuracy == pytest.approx(0.375)
    assert result.recall == pytest.approx(0.5)
    assert result.precision == pytest.approx(0.25)
    assert result.f1 == pytest.approx(1 / 3)
    assert result.roc_auc == pytest.approx(0.625)

    np.testing.assert_array_equal(result.confusion_matrix, [[1, 3], [1, 1]])


def test_mcc_favors_discrimination_when_positives_are_the_majority() -> None:
    y_true = pd.Series([1] * 80 + [0] * 20)
    predictions = pd.Series([1] * 64 + [0] * 16 + [1] * 4 + [0] * 16)

    majority = EvaluationResult.from_predictions(
        y_true, pd.Series(1, index=y_true.index)
    )
    model = EvaluationResult.from_predictions(y_true, predictions)
    inverted_labels = EvaluationResult.from_predictions(1 - y_true, 1 - predictions)

    assert majority.f1 > model.f1
    assert majority.matthews_corrcoef == 0
    assert model.matthews_corrcoef == pytest.approx(0.514496, abs=1e-6)
    assert inverted_labels.matthews_corrcoef == pytest.approx(model.matthews_corrcoef)


@pytest.mark.parametrize(
    ("predictions", "expected"), [([0, 1], 1), ([1, 0], -1), ([0, 0], 0)]
)
def test_mcc_without_probabilities(predictions: list[int], expected: int) -> None:
    result = EvaluationResult.from_predictions(
        pd.Series([0, 1]), pd.Series(predictions)
    )

    assert result.matthews_corrcoef == expected


def test_from_predictions_preserves_series() -> None:
    index = pd.Index([42, 7, 99, 12], name="sample")
    y_true = pd.Series([0, 0, 1, 1], index=index, name="actual")
    y_pred = pd.Series([0, 1, 0, 1], index=index, name="predicted")
    y_score = pd.Series([0.1, 0.4, 0.35, 0.8], index=index, name="probability")

    result = EvaluationResult.from_predictions(y_true, y_pred, y_score)

    pd.testing.assert_series_equal(result.y_true, y_true)
    pd.testing.assert_series_equal(result.y_pred, y_pred)
    assert result.y_score is not None
    pd.testing.assert_series_equal(result.y_score, y_score)


def test_from_predictions_without_scores_marks_roc_auc_as_nan() -> None:
    y_true = pd.Series([0, 0, 1, 1])
    y_pred = pd.Series([0, 1, 0, 1])

    result = EvaluationResult.from_predictions(y_true, y_pred)

    assert result.y_score is None
    assert math.isnan(result.roc_auc)
    assert result.balanced_accuracy == pytest.approx(0.5)
    assert result.f1 == pytest.approx(0.5)
    np.testing.assert_array_equal(result.confusion_matrix, [[1, 1], [1, 1]])
