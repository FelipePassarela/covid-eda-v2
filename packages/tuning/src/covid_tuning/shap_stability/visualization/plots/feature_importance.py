import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..components.figure import create_feature_figure

_MIN_VIOLIN_OBSERVATIONS = 3


class FeatureImportancePlot:
    def __init__(self, feature_names: list[str]) -> None:
        self._feature_names = feature_names

    def draw(self, per_fold: pd.DataFrame) -> Figure:
        violin_observations, tick_observations = self._split_observations(per_fold)

        figure = create_feature_figure(len(self._feature_names))
        with sns.axes_style("whitegrid"):
            axis = figure.subplots()
            self._draw_violins(axis, violin_observations)
            self._draw_observation_ticks(axis, tick_observations)
            self._format_importance_axis(axis)
            figure.suptitle("SHAP importance distribution", fontweight="bold")
        return figure

    def _split_observations(
        self, per_fold: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        is_displayed = per_fold["feature"].isin(self._feature_names)
        displayed = per_fold.loc[is_displayed, ["feature", "mean_abs_shap"]]
        observations = displayed.dropna(subset=["mean_abs_shap"])

        importances_by_feature = observations.groupby("feature")["mean_abs_shap"]
        observation_counts = importances_by_feature.transform("size")
        distinct_importances = importances_by_feature.transform("nunique")
        enough_observations = observation_counts.ge(_MIN_VIOLIN_OBSERVATIONS)
        has_variation = distinct_importances.gt(1)
        use_violin = enough_observations & has_variation
        return observations.loc[use_violin], observations.loc[~use_violin]

    def _draw_violins(self, axis: Axes, observations: pd.DataFrame) -> None:
        if observations.empty:
            return

        sns.violinplot(
            data=observations,
            x="mean_abs_shap",
            y="feature",
            order=self._feature_names,
            cut=0,
            density_norm="width",
            inner="box",
            inner_kws={"box_width": 7.0, "whis_width": 1.05},
            color=sns.color_palette("deep")[0],
            ax=axis,
        )

    def _draw_observation_ticks(self, axis: Axes, observations: pd.DataFrame) -> None:
        if observations.empty:
            return

        unique_observations = observations.drop_duplicates()
        tick_importances = unique_observations["mean_abs_shap"].to_numpy(dtype=float)
        feature_positions = {
            feature: index for index, feature in enumerate(self._feature_names)
        }
        tick_centers = (
            unique_observations["feature"].map(feature_positions).to_numpy(dtype=float)
        )
        half_tick_height = 0.10
        axis.vlines(
            tick_importances,
            tick_centers - half_tick_height,
            tick_centers + half_tick_height,
            color="0.3",
            linewidth=1.3,
            clip_on=False,
        )

    def _format_importance_axis(self, axis: Axes) -> None:
        row_count = len(self._feature_names)
        axis.set_yticks(range(row_count), labels=self._feature_names)
        axis.set_ylim(max(1, row_count) - 0.5, -0.5)
        axis.set_xlim(left=0)
        axis.set(xlabel="Mean |SHAP| per outer fold", ylabel="")
        axis.set_title("Folds where the feature was selected", pad=9)
        axis.grid(visible=True, axis="x")
        axis.grid(visible=False, axis="y")
