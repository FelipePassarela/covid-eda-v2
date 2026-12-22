"""Summarize SHAP values across fitted, held-out outer folds."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier

from covid_common.pipeline import split_pipeline
from covid_common.shap import (
    calculate_shap_importances,
    create_shap_explanation,
    extract_background_from,
    model_for_shap,
)
from covid_tuning.eval.result import OuterFoldResult, TuningEvaluationResult

from .ranking import rank_features
from .result import ShapStabilityResult
from .spec import ShapStabilitySpec


@dataclass(frozen=True)
class _FoldExplanation:
    ranked_importances: pd.DataFrame
    sample_values: pd.DataFrame


def calculate_shap_stability(
    cv_result: TuningEvaluationResult,
    X: pd.DataFrame,
    spec: ShapStabilitySpec,
) -> ShapStabilityResult:
    """Explain each outer test split against a sample of its outer training split.

    X must have the same rows in the same order as the cross-validation input.
    Frequencies use all outer folds. SHAP statistics use the folds in which
    the fitted pipeline selected the feature. Equal importances are ranked
    by feature name. Sample summaries average signed SHAP values by the
    sample's position in X and feature across available test explanations,
    and keep the corresponding input feature values.
    """
    folds = cv_result.outer_folds
    if not folds:
        raise ValueError("SHAP stability requires fitted outer folds")

    explanations = [_explain_fold(fold, X, spec) for fold in folds]
    per_fold = pd.concat(
        (explanation.ranked_importances for explanation in explanations),
        ignore_index=True,
    )
    per_feature = _summarize_features(per_fold, n_folds=len(folds))
    per_sample = _summarize_samples(
        [explanation.sample_values for explanation in explanations], X
    )
    return ShapStabilityResult(
        per_fold=per_fold,
        per_feature=rank_features(per_feature),
        per_sample=per_sample,
    )


def _explain_fold(
    fold: OuterFoldResult, X: pd.DataFrame, spec: ShapStabilitySpec
) -> _FoldExplanation:
    X_train = X.iloc[fold.train_indices]
    X_test = X.iloc[fold.test_indices]
    importances, sample_values = _calculate_fold_shap(
        fold.pipeline, X_train, X_test, spec
    )
    sample_positions = pd.Index(fold.test_indices, name="sample_position")
    sample_values = sample_values.set_axis(sample_positions, axis="index").rename_axis(
        columns="feature"
    )
    ranked = _rank_fold_importances(importances, fold, top_k=spec.top_k)
    return _FoldExplanation(ranked_importances=ranked, sample_values=sample_values)


def _rank_fold_importances(
    importances: pd.DataFrame, fold: OuterFoldResult, *, top_k: int
) -> pd.DataFrame:
    ranked = importances.sort_values(
        ["mean_abs_shap", "feature"], ascending=[False, True]
    )
    ranks = np.arange(1, len(ranked) + 1)
    return ranked.assign(
        repeat=fold.repeat,
        fold=fold.fold,
        rank=ranks,
        in_top_k=ranks <= top_k,
    )


def _calculate_fold_shap(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    spec: ShapStabilitySpec,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    preprocessor, classifier = split_pipeline(pipeline)
    X_foreground = _transform_features(preprocessor, X_test)

    if isinstance(classifier, DummyClassifier):
        return _dummy_fold_shap(X_foreground)

    X_reference = extract_background_from(
        X_train, n_samples=spec.background_size, random_state=spec.seed
    )
    X_background = _transform_features(preprocessor, X_reference)
    model = model_for_shap(classifier, positive_label=1)
    explanation = create_shap_explanation(
        X_background, X_foreground, model, seed=spec.seed
    )

    sample_values = pd.DataFrame(
        explanation.values, columns=explanation.feature_names, copy=False
    )

    return calculate_shap_importances(explanation), sample_values


def _dummy_fold_shap(X_foreground: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Dummy predictions are independent of the features, even when randomized.
    importances = pd.DataFrame({"feature": X_foreground.columns, "mean_abs_shap": 0.0})
    sample_values = pd.DataFrame(
        0.0, index=X_foreground.index, columns=X_foreground.columns
    )
    return importances, sample_values


def _transform_features(preprocessor: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    if not preprocessor.steps:
        return X

    transformed = preprocessor.transform(X)
    if isinstance(transformed, pd.DataFrame):
        return transformed

    feature_names = preprocessor.get_feature_names_out()
    return pd.DataFrame(transformed, index=X.index, columns=feature_names)


def _summarize_features(per_fold: pd.DataFrame, *, n_folds: int) -> pd.DataFrame:
    # Folds outside the Top-K contribute zero, including folds without a row.
    top_k_shap = per_fold["mean_abs_shap"].where(per_fold["in_top_k"], 0.0)
    contributions = per_fold.assign(top_k_shap=top_k_shap)
    summary = contributions.groupby("feature", as_index=False).agg(
        top_k_sum=("top_k_shap", "sum"),
        selected_folds=("fold", "size"),
        top_k_folds=("in_top_k", "sum"),
        mean_abs_shap=("mean_abs_shap", "mean"),
        std_abs_shap=("mean_abs_shap", "std"),
    )
    top_k_importance = summary.pop("top_k_sum") / n_folds
    return summary.assign(
        top_k_importance=top_k_importance,
        selection_frequency=summary["selected_folds"] / n_folds,
        top_k_frequency=summary["top_k_folds"] / n_folds,
    )


def _summarize_samples(
    fold_values: list[pd.DataFrame], X: pd.DataFrame
) -> pd.DataFrame:
    # Concatenation aligns columns by feature and leaves unselected features missing.
    by_sample = pd.concat(fold_values).groupby(level="sample_position")
    mean_shap = by_sample.mean()
    feature_values = X.reset_index(drop=True).reindex_like(mean_shap)
    feature_values = feature_values.rename_axis(
        index="sample_position", columns="feature"
    )
    summary = pd.DataFrame(
        {
            "mean_shap": mean_shap.stack(),
            "n_explanations": by_sample.count().stack(),
            "feature_value": feature_values.stack(),
        }
    )
    return summary.dropna(subset=["mean_shap"]).reset_index()
