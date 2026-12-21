from typing import Literal

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def create_figure(
    *, width: float, height: float, layout: Literal["constrained"] | None = None
) -> Figure:
    """Attach a renderer for text measurement and export without pyplot registration."""
    figure = Figure(figsize=(width, height), layout=layout)
    FigureCanvasAgg(figure)
    return figure


def create_feature_figure(feature_count: int, *, width: float = 8.0) -> Figure:
    height = max(4.3, 2.4 + 0.34 * feature_count)
    return create_figure(width=width, height=height, layout="constrained")
