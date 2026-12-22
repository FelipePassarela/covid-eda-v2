from matplotlib.figure import Figure
from seaborn import heatmap

from covid_tuning.eval.result import ConfusionMatrix


def plot_confusion_matrix(matrix: ConfusionMatrix, *, normalized: bool) -> Figure:
    figure = Figure(figsize=(5, 4), layout="constrained")
    ax = figure.subplots()
    labels = ["Negative", "Positive"]
    heatmap(
        matrix.normalized() if normalized else matrix.as_array(),
        ax=ax,
        annot=True,
        annot_kws={"fontsize": 14},
        fmt=".1%" if normalized else "d",
        cmap="Blues",
        vmin=0,
        vmax=1 if normalized else None,
        cbar=False,
        square=True,
        xticklabels=labels,
        yticklabels=labels,
    )
    title = (
        "Share within each actual class" if normalized else "Accumulated predictions"
    )
    ax.set(title=f"Outer CV · {title}", xlabel="Predicted", ylabel="Actual")
    ax.tick_params(axis="y", labelrotation=0)
    return figure
