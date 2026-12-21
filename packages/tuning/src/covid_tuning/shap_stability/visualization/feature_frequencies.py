import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from ..ranking import select_features_by_frequency

SELECTION_COLOR = "#527c94"
TOP_K_COLOR = "#1e6958"


def draw_frequency_bars(
    axis: Axes, values: pd.Series, *, color: str, label: str, offset: float = 0
) -> None:
    positions = np.arange(len(values)) + offset
    bars = axis.barh(
        positions, values, height=0.38 if offset else 0.68, color=color, label=label
    )
    for bar, value in zip(bars, values, strict=True):
        inside = value >= 0.5
        axis.annotate(
            f"{value:.0%}",
            (value, bar.get_y() + bar.get_height() / 2),
            xytext=(-4 if inside else 4, 0),
            textcoords="offset points",
            va="center",
            ha="right" if inside else "left",
            color="white" if inside else "#263843",
            fontsize=8,
        )
    axis.set_xlim(0, 1)
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    style_bar_axis(axis)


def style_bar_axis(axis: Axes) -> None:
    axis.grid(axis="x", color="#e2e8ef")
    axis.set_axisbelow(True)
    sns.despine(ax=axis)


def draw_feature_frequencies(
    figure: Figure, per_feature: pd.DataFrame, *, max_display: int, top_k: int
) -> None:
    features = select_features_by_frequency(per_feature, max_display=max_display)
    axis = figure.subplots()
    draw_frequency_bars(
        axis,
        features["selection_frequency"],
        color=SELECTION_COLOR,
        label="Selected",
        offset=-0.2,
    )
    draw_frequency_bars(
        axis,
        features["top_k_frequency"],
        color=TOP_K_COLOR,
        label=f"Top-{top_k}",
        offset=0.2,
    )
    axis.set_yticks(range(len(features)), labels=features["feature"])
    axis.invert_yaxis()
    axis.set_xlabel("Frequency across all outer folds")
    figure.legend(loc="outside lower center", ncols=2, frameon=False)
    figure.suptitle("Feature selection frequency", fontweight="bold")
