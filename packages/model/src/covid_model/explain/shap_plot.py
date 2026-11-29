import shap
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from shap import Explanation


def plot_shap_explanation(explanation: Explanation, max_display: int = 25) -> Figure:
    fig = plt.figure()
    shap.plots.beeswarm(explanation, show=False, max_display=max_display)
    fig.tight_layout()
    return fig
