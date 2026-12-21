import shap
from matplotlib.figure import Figure
from shap import Explanation

from covid_common.visualization import create_figure


class BeeswarmPlot:
    def __init__(self, *, max_display: int) -> None:
        self._max_display = max_display

    def draw(self, explanation: Explanation) -> Figure:
        visible_rows = min(explanation.values.shape[1], self._max_display)
        figure = create_figure(width=8, height=1.5 + 0.4 * visible_rows)
        shap.plots.beeswarm(
            explanation,
            max_display=self._max_display,
            ax=figure.subplots(),
            plot_size=None,
            show=False,
        )
        figure.tight_layout()
        return figure
