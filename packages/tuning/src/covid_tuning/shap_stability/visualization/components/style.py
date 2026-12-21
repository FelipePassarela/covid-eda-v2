import seaborn as sns
from matplotlib.axes import Axes

SELECTION_COLOR = "#527c94"
TOP_K_COLOR = "#1e6958"
IMPORTANCE_COLOR = "#775991"


def style_bar_axis(axis: Axes) -> None:
    axis.grid(axis="x", color="#e2e8ef")
    axis.set_axisbelow(True)
    sns.despine(ax=axis)
