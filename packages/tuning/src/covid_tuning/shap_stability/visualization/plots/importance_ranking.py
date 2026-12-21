import pandas as pd
from matplotlib.figure import Figure

from ...ranking import select_features_by_importance
from ..components.bars import draw_importance_bars
from ..components.figure import create_feature_figure
from ..spec import ShapPlotSpec


class ImportanceRankingPlot:
    def __init__(self, spec: ShapPlotSpec) -> None:
        self._spec = spec

    def draw(self, per_feature: pd.DataFrame) -> Figure:
        features = select_features_by_importance(
            per_feature, max_display=self._spec.max_display
        )
        figure = create_feature_figure(len(features))
        axis = figure.subplots()
        draw_importance_bars(axis, features)
        axis.set_yticks(range(len(features)), labels=self._feature_labels(features))
        axis.invert_yaxis()
        axis.set_title(
            "Selected folds / total outer folds shown in parentheses", fontsize=10
        )
        axis.set_xlabel("Mean |SHAP| across selected folds")
        figure.suptitle("SHAP importance", fontweight="bold")
        return figure

    def _feature_labels(self, features: pd.DataFrame) -> list[str]:
        return [
            f"{name} ({count}/{self._spec.n_folds})"
            for name, count in zip(
                features["feature"], features["selected_folds"], strict=True
            )
        ]
