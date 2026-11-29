import numpy as np
import pandas as pd
import shap
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure


def draw_sample_beeswarm(
    figure: Figure, per_sample: pd.DataFrame, feature_names: list[str]
) -> None:
    figure.suptitle("SHAP contributions by sample", fontweight="bold", color="#342343")
    if not feature_names:
        return

    observations = per_sample.loc[per_sample["feature"].isin(feature_names)]
    observations = observations.reindex(
        columns=["feature", "mean_shap", "feature_value"]
    )
    feature_values = pd.to_numeric(observations["feature_value"], errors="coerce")
    feature_values = feature_values.where(np.isfinite(feature_values))
    observations = observations.assign(feature_value=feature_values)
    by_feature = {
        feature: rows for feature, rows in observations.groupby("feature", sort=False)
    }
    axes = figure.subplots(
        nrows=len(feature_names), sharex=True, squeeze=False, gridspec_kw={"hspace": 0}
    )

    # Each feature can have a different set of explained samples.
    for feature, (axis,) in zip(feature_names, axes, strict=True):
        _draw_feature(axis, feature, by_feature.get(feature))
        axis.set_ylim(-0.5, 0.5)
        axis.set_xlabel("")
        axis.tick_params(axis="y", length=0)

    for axis in axes[:-1, 0]:
        axis.spines["bottom"].set_visible(False)
        axis.tick_params(axis="x", bottom=False, labelbottom=False)
    axes[-1, 0].set_xlabel("Mean out-of-fold SHAP value", color="#342343")
    if feature_values.notna().any():
        _add_feature_value_colorbar(figure, axes[:, 0].tolist())


def _draw_feature(axis: Axes, feature: str, rows: pd.DataFrame | None) -> None:
    if rows is None:
        axis.set_yticks([0], labels=[feature])
        axis.axvline(0, color="#999999", zorder=-1)
        axis.spines[["left", "top", "right"]].set_visible(False)
        return

    feature_values = rows["feature_value"]
    data = (
        feature_values.to_numpy(dtype=float, na_value=np.nan)[:, None]
        if feature_values.notna().any()
        else None
    )
    explanation = shap.Explanation(
        values=rows["mean_shap"].to_numpy(dtype=float)[:, None],
        data=data,
        feature_names=[feature],
    )
    shap.plots.beeswarm(
        explanation,
        ax=axis,
        plot_size=None,
        show=False,
        color=shap.plots.colors.red_blue if data is not None else "#777777",
        color_bar=False,
        axis_color="#342343",
        s=10,
    )


def _add_feature_value_colorbar(figure: Figure, axes: list[Axes]) -> None:
    # SHAP scales colors within each feature, so the shared legend is relative.
    scale = ScalarMappable(norm=Normalize(0, 1), cmap=shap.plots.colors.red_blue)
    colorbar = figure.colorbar(scale, ax=axes, aspect=40, shrink=0.85, pad=0.02)
    colorbar.set_ticks([0, 1], labels=["Low", "High"])
    colorbar.set_label("Feature value")
    colorbar.ax.tick_params(length=0)
    colorbar.outline.set_visible(False)
