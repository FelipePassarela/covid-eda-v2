from collections.abc import Generator
from contextlib import contextmanager

import numpy as np
import pandas as pd
import shap
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from .feature_order import select_features_by_frequency


@contextmanager
def plot_sample_beeswarm(
    per_sample: pd.DataFrame, per_feature: pd.DataFrame, *, max_display: int
) -> Generator[Figure]:
    figure = plt.figure()
    try:
        if not per_sample.empty:
            explanation = _sample_explanation(per_sample, per_feature)
            feature_order = np.arange(explanation.values.shape[1])
            shap.plots.beeswarm(
                explanation,
                order=feature_order,
                show=False,
                max_display=max_display,
            )
            figure.tight_layout()
        yield figure
    finally:
        plt.close(figure)


def _sample_explanation(
    per_sample: pd.DataFrame, per_feature: pd.DataFrame
) -> shap.Explanation:
    ranked_features = _rank_explained_features(per_sample, per_feature)
    feature_order = ranked_features["feature"].tolist()

    shap_by_sample = per_sample.pivot(
        index="sample_position", columns="feature", values="mean_shap"
    )
    ordered_shap = shap_by_sample.reindex(columns=feature_order)
    feature_values = _aligned_feature_values(per_sample, ordered_shap)
    labels = _frequency_labels(ranked_features)

    return shap.Explanation(
        values=ordered_shap.to_numpy(dtype=float),
        data=feature_values,
        feature_names=labels,
    )


def _rank_explained_features(
    per_sample: pd.DataFrame, per_feature: pd.DataFrame
) -> pd.DataFrame:
    sample_features = per_sample["feature"].unique()
    has_sample_values = per_feature["feature"].isin(sample_features)
    explained_features = per_feature.loc[has_sample_values]
    return select_features_by_frequency(
        explained_features, max_display=len(explained_features)
    )


def _aligned_feature_values(
    per_sample: pd.DataFrame, shap_values: pd.DataFrame
) -> pd.DataFrame | None:
    if "feature_value" not in per_sample.columns:
        return None

    feature_values = per_sample.pivot(
        index="sample_position", columns="feature", values="feature_value"
    )
    aligned_values = feature_values.reindex_like(shap_values)
    return aligned_values.infer_objects()


def _frequency_labels(features: pd.DataFrame) -> list[str]:
    # Selection is nonzero for every ranked feature and uses all folds as denominator.
    reference_feature = features.iloc[0]
    total_folds = round(
        reference_feature["selected_folds"] / reference_feature["selection_frequency"]
    )
    return [
        f"{feature} (Top K {top_k}/{total_folds} · Selected {selected}/{total_folds})"
        for feature, top_k, selected in zip(
            features["feature"],
            features["top_k_folds"],
            features["selected_folds"],
            strict=True,
        )
    ]
