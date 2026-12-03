from collections.abc import Generator
from contextlib import contextmanager

import pandas as pd
import shap
from matplotlib import pyplot as plt
from matplotlib.figure import Figure


@contextmanager
def plot_sample_beeswarm(
    per_sample: pd.DataFrame, *, max_display: int
) -> Generator[Figure]:
    figure = plt.figure()
    try:
        if not per_sample.empty:
            explanation = _sample_explanation(per_sample)
            importance = pd.DataFrame(explanation.values).abs().mean()
            feature_order = importance.sort_values(
                ascending=False, kind="stable"
            ).index.to_numpy()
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


def _sample_explanation(per_sample: pd.DataFrame) -> shap.Explanation:
    values = per_sample.pivot(
        index="sample_position", columns="feature", values="mean_shap"
    )
    feature_data = (
        per_sample.pivot(
            index="sample_position", columns="feature", values="feature_value"
        ).infer_objects()
        if "feature_value" in per_sample
        else None
    )
    return shap.Explanation(
        values=values.to_numpy(dtype=float),
        data=feature_data,
        feature_names=values.columns.tolist(),
    )
