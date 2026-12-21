import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..ranking import select_features_by_importance, select_features_by_mean_rank
from .feature_frequencies import (
    SELECTION_COLOR,
    TOP_K_COLOR,
    draw_frequency_bars,
    style_bar_axis,
)


def draw_importance_ranking(
    figure: Figure, per_feature: pd.DataFrame, *, max_display: int, n_folds: int
) -> None:
    features = select_features_by_importance(per_feature, max_display=max_display)
    axis = figure.subplots()
    _draw_importance_bars(axis, features)
    labels = [
        f"{name} ({count}/{n_folds})"
        for name, count in zip(
            features["feature"], features["selected_folds"], strict=True
        )
    ]
    axis.set_yticks(range(len(features)), labels=labels)
    axis.invert_yaxis()
    axis.set_title(
        "Selected folds / total outer folds shown in parentheses", fontsize=10
    )
    axis.set_xlabel("Mean |SHAP| across selected folds")
    figure.suptitle("SHAP importance", fontweight="bold")


def draw_combined_ranking(
    figure: Figure, per_feature: pd.DataFrame, *, max_display: int, top_k: int
) -> None:
    features = select_features_by_mean_rank(per_feature, max_display=max_display)
    selection, top, importance = figure.subplots(1, 3, sharey=True)
    draw_frequency_bars(
        selection,
        features["selection_frequency"],
        color=SELECTION_COLOR,
        label="Selected",
    )
    draw_frequency_bars(
        top, features["top_k_frequency"], color=TOP_K_COLOR, label=f"Top-{top_k}"
    )
    _draw_importance_bars(importance, features)
    selection.set_yticks(range(len(features)), labels=features["feature"])
    selection.invert_yaxis()
    selection.set_title("Selection frequency")
    top.set_title(f"Top-{top_k} frequency")
    importance.set_title("Mean |SHAP|")
    selection.set_xlabel("All outer folds")
    top.set_xlabel("All outer folds")
    importance.set_xlabel("Selected folds only")
    figure.suptitle("Features ordered by equally weighted mean rank", fontweight="bold")


def _draw_importance_bars(axis: Axes, features: pd.DataFrame) -> None:
    values = features["mean_abs_shap"]
    bars = axis.barh(range(len(values)), values, height=0.68, color="#775991")
    axis.bar_label(bars, fmt="%.3g", padding=4, fontsize=8)
    axis.set_xlim(0, 1.4 * values.max() if values.max() > 0 else 1)
    style_bar_axis(axis)
