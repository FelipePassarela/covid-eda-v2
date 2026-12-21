import pandas as pd
from matplotlib.figure import Figure

from ..components.bars import draw_frequency_bars
from ..components.figure import create_feature_figure
from ..components.style import SELECTION_COLOR, TOP_K_COLOR
from ..spec import ShapPlotSpec


class FeatureFrequenciesPlot:
    def __init__(self, spec: ShapPlotSpec) -> None:
        self._spec = spec

    def draw(self, features: pd.DataFrame) -> Figure:
        figure = create_feature_figure(len(features))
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
            label=f"Top-{self._spec.top_k}",
            offset=0.2,
        )
        axis.set_yticks(range(len(features)), labels=features["feature"])
        axis.invert_yaxis()
        axis.set_xlabel("Frequency across all outer folds")
        figure.legend(loc="outside lower center", ncols=2, frameon=False)
        figure.suptitle("Feature selection frequency", fontweight="bold")
        return figure
