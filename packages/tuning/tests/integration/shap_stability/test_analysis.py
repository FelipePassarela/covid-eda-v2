from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from imblearn.pipeline import Pipeline
from numpy.typing import NDArray
from shap import Explanation
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from covid_tuning.eval import OuterFoldResult, TuningEvaluationResult
from covid_tuning.eval.result import ConfusionMatrix
from covid_tuning.shap_stability import ShapStabilitySpec, calculate_shap_stability
from covid_tuning.shap_stability.visualization import ShapPlotSpec, ShapStabilityFigures


def test_stability_uses_outer_test_rows_and_counts_features_across_all_folds() -> None:
    X = pd.DataFrame(
        {"shared": range(6), "first_only": range(2, 8), "second_only": range(4, 10)},
        index=pd.Index(range(100, 106)),
    )
    y = pd.Series([0, 1, 0, 1, 0, 1], index=X.index)
    first = np.arange(3, dtype=np.intp)
    second = np.arange(3, 6, dtype=np.intp)
    folds = (
        _fit_fold(X, y, 1, train=first, test=second, drop="second_only"),
        _fit_fold(X, y, 2, train=second, test=first, drop="first_only"),
    )
    explanations = [
        _explanation(["shared", "first_only"], [2.0, 4.0]),
        _explanation(["shared", "second_only"], [-6.0, -3.0]),
    ]
    spec = ShapStabilitySpec(top_k=1, background_size=2)

    with patch(
        "covid_tuning.shap_stability.analysis.create_shap_explanation",
        side_effect=explanations,
    ) as explain:
        stability = calculate_shap_stability(_evaluation_with_folds(*folds), X, spec)

    for fold, call in zip(folds, explain.call_args_list, strict=True):
        background, foreground = call.args[:2]
        assert len(background) == spec.background_size
        assert background.index.isin(X.iloc[fold.train_indices].index).all()
        pd.testing.assert_index_equal(foreground.index, X.iloc[fold.test_indices].index)

    summary = stability.per_feature.set_index("feature")
    assert summary.loc["shared", "selection_frequency"] == 1.0
    assert summary.loc["shared", "top_k_frequency"] == 0.5
    assert summary.loc["shared", "mean_abs_shap"] == 4.0
    assert summary.loc["shared", "std_abs_shap"] == pytest.approx(np.sqrt(8))
    assert summary.loc["first_only", "selection_frequency"] == 0.5
    assert summary.loc["first_only", "top_k_frequency"] == 0.5
    assert summary.loc["first_only", "mean_abs_shap"] == 4.0
    assert summary.loc["second_only", "top_k_frequency"] == 0.0

    # Only the second fold puts shared in the Top-1. Its first-fold SHAP is excluded.
    assert summary.loc["shared", "top_k_importance"] == 6.0 / 2
    assert summary.loc["first_only", "top_k_importance"] == 4.0 / 2
    assert summary.loc["second_only", "top_k_importance"] == 0.0


def test_beeswarm_uses_all_outer_folds_in_its_frequency_labels() -> None:
    X = pd.DataFrame(
        {feature: range(6) for feature in ("recurring", "secondary", "low", "peak")}
    )
    y = pd.Series([0, 1, 0, 1, 0, 1])
    train = np.arange(3, dtype=np.intp)
    test = np.arange(3, 6, dtype=np.intp)
    regular = _fit_fold(X, y, 1, train=train, test=test, drop="peak")
    peak = _fit_fold(X, y, 28, train=train, test=test, drop="secondary")
    short = _fit_fold(
        X, y, 29, train=train, test=test, drop=["recurring", "secondary", "peak"]
    )
    empty = _fit_fold_without_features(X, y, 30, train=train, test=test)
    regular_folds = tuple(replace(regular, fold=fold) for fold in range(1, 28))
    evaluation = _evaluation_with_folds(*regular_folds, peak, short, empty)
    spec = ShapStabilitySpec(top_k=2)
    regular_explanation = _explanation(["recurring", "secondary", "low"], [3, 2, 1])
    explanations = [regular_explanation] * len(regular_folds) + [
        _explanation(["recurring", "low", "peak"], [3, 1, 100]),
        _explanation(["low"], [1]),
    ]

    with patch(
        "covid_tuning.shap_stability.analysis.create_shap_explanation",
        side_effect=explanations,
    ):
        stability = calculate_shap_stability(evaluation, X, spec)

    per_feature = stability.per_feature.set_index("feature")
    assert per_feature.loc["peak", "top_k_frequency"] == 1 / 30
    assert per_feature.loc["peak", "top_k_importance"] == 100 / 30
    short_fold_importances = stability.per_fold.loc[
        stability.per_fold["fold"].eq(short.fold)
    ]
    assert short_fold_importances["feature"].tolist() == ["low"]
    assert short_fold_importances["in_top_k"].tolist() == [True]

    plot_spec = ShapPlotSpec(top_k=spec.top_k, n_folds=30)
    figures = ShapStabilityFigures.from_result(stability, plot_spec)
    combined_labels = figures.combined_ranking.axes[0].get_yticklabels()
    assert [label.get_text() for label in combined_labels] == [
        "peak",
        "recurring",
        "secondary",
        "low",
    ]
    labels = figures.sample_beeswarm.axes[0].get_yticklabels()
    assert [label.get_text() for label in reversed(labels)] == [
        "recurring (Top K 28/30 · Selected 28/30)",
        "secondary (Top K 27/30 · Selected 27/30)",
        "low (Top K 1/30 · Selected 29/30)",
        "peak (Top K 1/30 · Selected 1/30)",
    ]


def test_stability_averages_signed_shap_by_sample_position_across_repeats() -> None:
    X = pd.DataFrame(
        {"shared": range(4), "first_only": range(4), "second_only": range(4)},
        index=[10, 10, 20, 20],
    )
    y = pd.Series([0, 1, 0, 1], index=X.index)
    first = np.array([0, 1], dtype=np.intp)
    second = np.array([2, 3], dtype=np.intp)
    folds = (
        _fit_fold(X, y, 1, train=second, test=first[::-1], drop="second_only"),
        _fit_fold(X, y, 2, train=first, test=second, drop="first_only"),
        _fit_fold(X, y, 1, train=second, test=first, drop="first_only", repeat=2),
        _fit_fold(X, y, 2, train=first, test=second, drop="first_only", repeat=2),
    )
    explanations = [
        Explanation(
            values=np.array([[2.0, 1.0], [4.0, 3.0]]),
            feature_names=["shared", "first_only"],
        ),
        Explanation(
            values=np.array([[-3.0, 2.0], [1.0, -2.0]]),
            feature_names=["shared", "second_only"],
        ),
        Explanation(
            values=np.array([[-4.0, 4.0], [6.0, -6.0]]),
            feature_names=["shared", "second_only"],
        ),
        Explanation(
            values=np.array([[1.0, 2.0], [3.0, 4.0]]),
            feature_names=["shared", "second_only"],
        ),
    ]

    with patch(
        "covid_tuning.shap_stability.analysis.create_shap_explanation",
        side_effect=explanations,
    ) as explain:
        stability = calculate_shap_stability(
            _evaluation_with_folds(*folds), X, ShapStabilitySpec()
        )

    assert explain.call_count == len(folds)
    per_sample = stability.per_sample.set_index(["sample_position", "feature"])
    assert per_sample.index.is_unique
    assert len(per_sample) == 10
    shared = per_sample.xs("shared", level="feature").sort_index()
    assert shared.index.tolist() == [0, 1, 2, 3]
    assert shared["mean_shap"].tolist() == [0.0, 4.0, -1.0, 2.0]
    assert shared["n_explanations"].tolist() == [2, 2, 2, 2]
    assert shared["feature_value"].tolist() == [0, 1, 2, 3]
    assert per_sample.loc[(0, "first_only"), "mean_shap"] == 3.0
    assert per_sample.loc[(0, "first_only"), "n_explanations"] == 1
    assert (2, "first_only") not in per_sample.index


def test_stability_reports_zero_importance_for_a_dummy_classifier() -> None:
    X = pd.DataFrame({"beta": [0, 1, np.nan], "alpha": [4, 5, 6]})
    train = np.array([0, 1], dtype=np.intp)
    test = np.array([2], dtype=np.intp)
    pipeline = Pipeline([("classifier", DummyClassifier(strategy="stratified"))])
    pipeline.fit(X.iloc[train], [0, 1])
    evaluation = _evaluation_with_folds(OuterFoldResult(1, 1, pipeline, train, test))

    stability = calculate_shap_stability(evaluation, X, ShapStabilitySpec(top_k=1))

    assert stability.per_fold["feature"].tolist() == ["alpha", "beta"]
    assert stability.per_fold["mean_abs_shap"].tolist() == [0.0, 0.0]
    assert stability.per_fold["in_top_k"].tolist() == [True, False]
    per_sample = stability.per_sample.sort_values("feature")
    assert per_sample["sample_position"].tolist() == [2, 2]
    assert per_sample["feature"].tolist() == ["alpha", "beta"]
    assert per_sample["mean_shap"].tolist() == [0.0, 0.0]
    assert per_sample["n_explanations"].tolist() == [1, 1]
    np.testing.assert_allclose(per_sample["feature_value"].to_numpy(), [6.0, np.nan])


def _fit_fold(
    X: pd.DataFrame,
    y: pd.Series,
    fold: int,
    *,
    train: NDArray[np.intp],
    test: NDArray[np.intp],
    drop: str | list[str],
    repeat: int = 1,
) -> OuterFoldResult:
    selected_features = X.columns.drop(drop).tolist()
    selector = ColumnTransformer(
        [("selected", "passthrough", selected_features)],
        verbose_feature_names_out=False,
    )
    pipeline = Pipeline([("selector", selector), ("classifier", LogisticRegression())])
    pipeline.fit(X.iloc[train], y.iloc[train])
    return OuterFoldResult(repeat, fold, pipeline, train, test)


def _fit_fold_without_features(
    X: pd.DataFrame,
    y: pd.Series,
    fold: int,
    *,
    train: NDArray[np.intp],
    test: NDArray[np.intp],
) -> OuterFoldResult:
    selector = ColumnTransformer([], remainder="drop").set_output(transform="pandas")
    pipeline = Pipeline([("selector", selector), ("classifier", DummyClassifier())])
    pipeline.fit(X.iloc[train], y.iloc[train])
    return OuterFoldResult(1, fold, pipeline, train, test)


def _evaluation_with_folds(*folds: OuterFoldResult) -> TuningEvaluationResult:
    return TuningEvaluationResult(
        mean_test_scores={},
        mean_train_scores={},
        std_test_scores={},
        std_train_scores={},
        params_per_fold=[],
        cv_report=pd.DataFrame(),
        accumulated_confusion_matrix=ConfusionMatrix(0, 0, 0, 0),
        outer_folds=folds,
    )


def _explanation(features: list[str], values: list[float]) -> Explanation:
    return Explanation(values=np.tile(values, (3, 1)), feature_names=features)
