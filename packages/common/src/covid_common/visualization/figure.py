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
