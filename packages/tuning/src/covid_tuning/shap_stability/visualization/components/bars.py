import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import PercentFormatter

from .style import IMPORTANCE_COLOR, style_bar_axis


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


def draw_importance_bars(axis: Axes, features: pd.DataFrame) -> None:
    values = features["mean_abs_shap"]
    bars = axis.barh(range(len(values)), values, height=0.68, color=IMPORTANCE_COLOR)
    axis.bar_label(bars, fmt="%.3g", padding=4, fontsize=8)
    axis.set_xlim(0, 1.4 * values.max() if values.max() > 0 else 1)
    style_bar_axis(axis)
