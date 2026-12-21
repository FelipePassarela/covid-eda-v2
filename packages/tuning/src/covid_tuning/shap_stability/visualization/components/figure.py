from matplotlib.figure import Figure

from covid_common.visualization import create_figure


def create_feature_figure(feature_count: int, *, width: float = 8.0) -> Figure:
    height = max(4.3, 2.4 + 0.34 * feature_count)
    return create_figure(width=width, height=height, layout="constrained")
