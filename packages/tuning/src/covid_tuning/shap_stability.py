"""Summarize feature importance across fitted, held-out outer folds."""

from dataclasses import dataclass
from typing import Annotated

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from pydantic import Field, PositiveInt
from pydantic.dataclasses import dataclass as pydantic_dataclass
from sklearn.dummy import DummyClassifier

from covid_common.constants import RANDOM_STATE
from covid_common.pipeline import split_pipeline
from covid_common.shap import (
    calculate_shap_importances,
    create_shap_explanation,
    extract_background_from,
    model_for_shap,
)
from covid_tuning.eval.result import OuterFoldResult, TuningEvaluationResult


@pydantic_dataclass(frozen=True)
class ShapStabilitySpec:
    """Configure each fold's ranking and SHAP reference sample."""

    top_k: PositiveInt = 5
    background_size: PositiveInt = 100
    seed: Annotated[int, Field(ge=0, lt=2**32)] = RANDOM_STATE


@dataclass(frozen=True)
class ShapStabilityResult:
    """Feature importances by outer fold and their summary by feature."""

    per_fold: pd.DataFrame
    per_feature: pd.DataFrame


def calculate_shap_stability(
    cv_result: TuningEvaluationResult,
    X: pd.DataFrame,
    spec: ShapStabilitySpec,
) -> ShapStabilityResult:
    """Explain each outer test split against a sample of its outer training split.

    X must have the same rows in the same order as the cross-validation input.
    Frequencies use all outer folds. SHAP statistics use the folds in which
    the fitted pipeline selected the feature. Equal importances are ranked
    by feature name.
    """
    folds = cv_result.outer_folds
    if not folds:
        raise ValueError("SHAP stability requires fitted outer folds")

    fold_importances = [_explain_fold(fold, X, spec) for fold in folds]
    per_fold = pd.concat(fold_importances, ignore_index=True)
    per_feature = _summarize_features(per_fold, n_folds=len(folds))
    return ShapStabilityResult(per_fold=per_fold, per_feature=per_feature)


def _explain_fold(
    fold: OuterFoldResult, X: pd.DataFrame, spec: ShapStabilitySpec
) -> pd.DataFrame:
    X_train = X.iloc[fold.train_indices]
    X_test = X.iloc[fold.test_indices]
    importances = _calculate_fold_importances(fold.pipeline, X_train, X_test, spec)

    ranked = importances.sort_values(
        ["mean_abs_shap", "feature"], ascending=[False, True]
    )
    ranks = np.arange(1, len(ranked) + 1)
    return ranked.assign(
        repeat=fold.repeat,
        fold=fold.fold,
        rank=ranks,
        in_top_k=ranks <= spec.top_k,
    )


def _calculate_fold_importances(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    spec: ShapStabilitySpec,
) -> pd.DataFrame:
    preprocessor, classifier = split_pipeline(pipeline)
    X_foreground = _transform_features(preprocessor, X_test)
    if isinstance(classifier, DummyClassifier):
        # Dummy predictions are independent of the features, even when randomized.
        return pd.DataFrame({"feature": X_foreground.columns, "mean_abs_shap": 0.0})

    X_reference = extract_background_from(
        X_train, n_samples=spec.background_size, random_state=spec.seed
    )
    X_background = _transform_features(preprocessor, X_reference)
    model = model_for_shap(classifier, positive_label=1)
    explanation = create_shap_explanation(
        X_background, X_foreground, model, seed=spec.seed
    )
    return calculate_shap_importances(explanation)


def _transform_features(preprocessor: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    if not preprocessor.steps:
        return X

    transformed = preprocessor.transform(X)
    if isinstance(transformed, pd.DataFrame):
        return transformed

    feature_names = preprocessor.get_feature_names_out()
    return pd.DataFrame(transformed, index=X.index, columns=feature_names)


def _summarize_features(per_fold: pd.DataFrame, *, n_folds: int) -> pd.DataFrame:
    summary = per_fold.groupby("feature", as_index=False).agg(
        selected_folds=("fold", "size"),
        top_k_folds=("in_top_k", "sum"),
        mean_abs_shap=("mean_abs_shap", "mean"),
        std_abs_shap=("mean_abs_shap", "std"),
    )
    return summary.assign(
        selection_frequency=summary["selected_folds"] / n_folds,
        top_k_frequency=summary["top_k_folds"] / n_folds,
    )
