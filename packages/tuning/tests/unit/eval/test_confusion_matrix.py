import numpy as np

from covid_tuning.eval.result import ConfusionMatrix


def test_rows_are_actual_classes_and_columns_are_predictions() -> None:
    matrix = ConfusionMatrix.from_predictions(
        y_true=[1, 1, 1, 0, 0, 0, 0],
        y_pred=[0, 0, 1, 0, 0, 0, 1],
    )

    np.testing.assert_array_equal(matrix.as_array(), [[3, 1], [2, 1]])
    np.testing.assert_allclose(matrix.normalized(), [[0.75, 0.25], [2 / 3, 1 / 3]])


def test_missing_class_keeps_both_axes_and_normalizes_empty_row_to_zero() -> None:
    matrix = ConfusionMatrix.from_predictions(y_true=[1, 1], y_pred=[1, 1])

    np.testing.assert_array_equal(matrix.as_array(), [[0, 0], [0, 2]])
    np.testing.assert_array_equal(matrix.normalized(), [[0, 0], [0, 1]])
