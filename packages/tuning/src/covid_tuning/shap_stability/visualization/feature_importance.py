import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .feature_order import select_features_by_importance

_MIN_VIOLIN_OBSERVATIONS = 3


def draw_feature_importance(
    figure: Figure,
    per_fold: pd.DataFrame,
    per_feature: pd.DataFrame,
    *,
    max_display: int,
) -> None:
    features = select_features_by_importance(per_feature, max_display=max_display)
    feature_names = features["feature"].tolist()
    with sns.axes_style("whitegrid"):
        axis = figure.subplots()
        _draw_importance_distribution(axis, per_fold, feature_names)

        axis.set_yticks(range(len(feature_names)), labels=feature_names)
        axis.set_ylim(max(1, len(feature_names)) - 0.5, -0.5)
        axis.set_xlim(left=0)
        axis.set_xlabel("Mean |SHAP| per outer fold")
        axis.set_ylabel("")
        axis.set_title("Folds where the feature was selected", pad=9)
        axis.grid(visible=True, axis="x")
        axis.grid(visible=False, axis="y")
        figure.suptitle("SHAP importance distribution", fontweight="bold")


def _draw_importance_distribution(
    axis: Axes, per_fold: pd.DataFrame, feature_names: list[str]
) -> None:
    observations = per_fold.loc[
        per_fold["feature"].isin(feature_names), ["feature", "mean_abs_shap"]
    ].dropna(subset=["mean_abs_shap"])
    violin_observations = _violin_observations(observations)
    if not violin_observations.empty:
        sns.violinplot(
            data=violin_observations,
            x="mean_abs_shap",
            y="feature",
            order=feature_names,
            cut=0,
            density_norm="width",
            inner="box",
            inner_kws={"box_width": 7.0, "whis_width": 1.05},
            color=sns.color_palette("deep")[0],
            ax=axis,
        )
    tick_observations = observations.loc[
        ~observations["feature"].isin(violin_observations["feature"])
    ]
    _draw_observation_ticks(axis, tick_observations, feature_names)


def _violin_observations(observations: pd.DataFrame) -> pd.DataFrame:
    importances = observations.groupby("feature")["mean_abs_shap"]
    enough_observations = importances.transform("size").ge(_MIN_VIOLIN_OBSERVATIONS)
    has_variation = importances.transform("nunique").gt(1)
    return observations.loc[enough_observations & has_variation]


def _draw_observation_ticks(
    axis: Axes, observations: pd.DataFrame, feature_names: list[str]
) -> None:
    if observations.empty:
        return

    unique_observations = observations.drop_duplicates()
    feature_positions = {feature: index for index, feature in enumerate(feature_names)}
    tick_centers = (
        unique_observations["feature"].map(feature_positions).to_numpy(dtype=float)
    )
    half_tick_height = 0.10
    axis.vlines(
        unique_observations["mean_abs_shap"].to_numpy(dtype=float),
        tick_centers - half_tick_height,
        tick_centers + half_tick_height,
        color="0.3",
        linewidth=1.3,
        clip_on=False,
    )
