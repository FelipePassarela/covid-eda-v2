import numpy as np
import pandas as pd
import shap
from matplotlib.figure import Figure

from covid_common.visualization import create_figure

from ...ranking import select_features_by_frequency
from ..spec import ShapPlotSpec


class SampleBeeswarmPlot:
    def __init__(self, spec: ShapPlotSpec) -> None:
        self._spec = spec

    def draw(self, per_sample: pd.DataFrame, per_feature: pd.DataFrame) -> Figure:
        if per_sample.empty:
            return create_figure(width=8, height=4.3)

        explanation = _sample_explanation(per_sample, per_feature, self._spec.n_folds)
        feature_order = np.arange(explanation.values.shape[1])
        # SHAP disables automatic sizing when an explicit axis is supplied.
        visible_rows = min(len(feature_order), self._spec.max_display)
        figure = create_figure(width=8, height=1.5 + 0.4 * visible_rows)
        shap.plots.beeswarm(
            explanation,
            order=feature_order,
            show=False,
            max_display=self._spec.max_display,
            ax=figure.subplots(),
            plot_size=None,
        )
        figure.tight_layout()
        return figure


def _sample_explanation(
    per_sample: pd.DataFrame, per_feature: pd.DataFrame, n_folds: int
) -> shap.Explanation:
    ranked_features = _rank_explained_features(per_sample, per_feature)
    feature_order = ranked_features["feature"].tolist()

    shap_by_sample = per_sample.pivot(
        index="sample_position", columns="feature", values="mean_shap"
    )
    ordered_shap = shap_by_sample.reindex(columns=feature_order)
    feature_values = _aligned_feature_values(per_sample, ordered_shap)
    labels = _frequency_labels(ranked_features, n_folds)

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


def _frequency_labels(features: pd.DataFrame, total_folds: int) -> list[str]:
    return [
        f"{feature} (Top K {top_k}/{total_folds} · Selected {selected}/{total_folds})"
        for feature, top_k, selected in zip(
            features["feature"],
            features["top_k_folds"],
            features["selected_folds"],
            strict=True,
        )
    ]
