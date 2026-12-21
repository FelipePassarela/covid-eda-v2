import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..components.figure import create_feature_figure

_ABSENT_COLOR = "#e2e8ef"
_MARKER_OUTLINE = "#273b53"


class FoldHeatmapPlot:
    def __init__(self, feature_names: list[str]) -> None:
        self._feature_names = feature_names

    def draw(self, per_fold: pd.DataFrame) -> Figure:
        importances, top_k = _prepare_fold_matrices(per_fold, self._feature_names)
        fold_count = importances.shape[1]
        width = min(20.0, max(8.0, 4.0 + 0.28 * fold_count))
        figure = create_feature_figure(len(self._feature_names), width=width)

        axis = figure.subplots()
        _draw_importance_cells(axis, importances)
        _draw_top_k_markers(axis, top_k)
        _label_outer_folds(axis, importances)
        _add_heatmap_legend(figure)
        figure.suptitle("SHAP importance across outer folds", fontweight="bold")
        return figure


def _prepare_fold_matrices(
    per_fold: pd.DataFrame, feature_names: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Pivot before filtering so folds with no displayed feature keep their columns.
    pivot_indices = ["repeat", "fold"]
    importances = per_fold.pivot(
        index="feature", columns=pivot_indices, values="mean_abs_shap"
    )
    displayed = importances.sort_index(axis="columns").reindex(index=feature_names)
    top_k = per_fold.pivot(index="feature", columns=pivot_indices, values="in_top_k")
    return displayed, top_k.reindex_like(displayed)


def _draw_importance_cells(axis: Axes, importances: pd.DataFrame) -> None:
    magnitudes = np.ma.masked_invalid(importances.to_numpy(dtype=float))
    highest_importance = float(magnitudes.filled(0).max(initial=0.0))
    colorbar_ticks = [0] if highest_importance == 0 else None
    sns.heatmap(
        importances,
        mask=np.ma.getmaskarray(magnitudes),
        cmap=colormaps["viridis"].with_extremes(bad=_ABSENT_COLOR),
        vmin=0.0,
        vmax=highest_importance or 1.0,
        cbar_kws={"label": "Mean |SHAP| in outer test fold", "ticks": colorbar_ticks},
        xticklabels=False,
        yticklabels=False,
        ax=axis,
    )


def _draw_top_k_markers(axis: Axes, top_k: pd.DataFrame) -> None:
    marked_cells = top_k.eq(True).fillna(False).to_numpy(dtype=bool)
    top_rows, top_columns = np.nonzero(marked_cells)
    axis.scatter(
        top_columns + 0.5,
        top_rows + 0.5,
        s=24,
        color="white",
        edgecolors=_MARKER_OUTLINE,
    )


def _label_outer_folds(axis: Axes, importances: pd.DataFrame) -> None:
    folds = importances.columns
    fold_labels = [f"R{repeat} F{fold}" for repeat, fold in folds]
    axis.set_xticks(
        np.arange(len(folds)) + 0.5, labels=fold_labels, rotation=45, ha="right"
    )
    axis.set_yticks(
        np.arange(len(importances)) + 0.5, labels=importances.index.tolist()
    )
    axis.set(xlabel="Outer fold (R = repetition, F = fold)", ylabel="Feature")

    repeats = folds.get_level_values("repeat")
    repeat_boundaries = np.flatnonzero(repeats[1:] != repeats[:-1]) + 1
    for boundary in repeat_boundaries:
        axis.axvline(float(boundary), color="white", linewidth=1.4)


def _add_heatmap_legend(figure: Figure) -> None:
    absent = Patch(facecolor=_ABSENT_COLOR, label="Feature absent")
    top_k = Line2D(
        [],
        [],
        marker="o",
        linestyle="none",
        markerfacecolor="white",
        markeredgecolor=_MARKER_OUTLINE,
        label="In top-k",
    )
    figure.legend(
        handles=[absent, top_k], loc="outside lower center", ncols=2, frameon=False
    )
