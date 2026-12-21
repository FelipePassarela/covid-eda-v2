import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ...ranking import select_features_by_mean_rank
from ..components.bars import draw_frequency_bars, draw_importance_bars
from ..components.style import SELECTION_COLOR, TOP_K_COLOR
from ..spec import ShapPlotSpec


class CombinedRankingPlot:
    def __init__(self, spec: ShapPlotSpec) -> None:
        self._spec = spec

    def draw(self, figure: Figure, per_feature: pd.DataFrame) -> None:
        features = select_features_by_mean_rank(
            per_feature, max_display=self._spec.max_display
        )
        selection, top, importance = figure.subplots(1, 3, sharey=True)
        draw_frequency_bars(
            selection,
            features["selection_frequency"],
            color=SELECTION_COLOR,
            label="Selected",
        )
        draw_frequency_bars(
            top,
            features["top_k_frequency"],
            color=TOP_K_COLOR,
            label=f"Top-{self._spec.top_k}",
        )
        draw_importance_bars(importance, features)
        self._format_axes(selection, top, importance, features["feature"].tolist())
        figure.suptitle(
            "Features ordered by equally weighted mean rank", fontweight="bold"
        )

    def _format_axes(
        self, selection: Axes, top: Axes, importance: Axes, names: list[str]
    ) -> None:
        selection.set_yticks(range(len(names)), labels=names)
        selection.invert_yaxis()
        selection.set_title("Selection frequency")
        top.set_title(f"Top-{self._spec.top_k} frequency")
        importance.set_title("Mean |SHAP|")
        selection.set_xlabel("All outer folds")
        top.set_xlabel("All outer folds")
        importance.set_xlabel("Selected folds only")
