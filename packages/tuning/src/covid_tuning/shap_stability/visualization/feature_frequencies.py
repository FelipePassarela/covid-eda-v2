import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from .feature_order import select_features_by_frequency

_FREQUENCY_PALETTE = {"Selected": "#527c94", "In top-k": "#1e6958"}


def draw_feature_frequencies(
    figure: Figure, per_feature: pd.DataFrame, *, max_display: int
) -> None:
    features = select_features_by_frequency(per_feature, max_display=max_display)
    axis = figure.subplots()
    frequencies = features.rename(
        columns={"selection_frequency": "Selected", "top_k_frequency": "In top-k"}
    ).melt(
        id_vars="feature",
        value_vars=list(_FREQUENCY_PALETTE),
        var_name="frequency_type",
        value_name="frequency",
    )
    sns.barplot(
        data=frequencies,
        x="frequency",
        y="feature",
        order=features["feature"].tolist(),
        hue="frequency_type",
        hue_order=list(_FREQUENCY_PALETTE),
        palette=_FREQUENCY_PALETTE,
        errorbar=None,
        saturation=1,
        legend=False,
        ax=axis,
    )
    axis.set(xlim=(0.0, 1.0), xlabel="Frequency across all outer folds", ylabel="")
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    axis.grid(axis="x", color="#e2e8ef")
    axis.set_axisbelow(True)
    sns.despine(ax=axis)

    legend = [
        Patch(facecolor=color, label=label)
        for label, color in _FREQUENCY_PALETTE.items()
    ]
    figure.legend(handles=legend, loc="outside lower center", ncols=2, frameon=False)
    figure.suptitle("Feature selection frequency", fontweight="bold")
