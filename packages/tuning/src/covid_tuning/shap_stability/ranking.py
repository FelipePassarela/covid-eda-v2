import pandas as pd


def select_features_by_frequency(
    per_feature: pd.DataFrame, *, max_display: int
) -> pd.DataFrame:
    return per_feature.sort_values(
        ["top_k_frequency", "selection_frequency", "feature"],
        ascending=[False, False, True],
    ).head(max_display)


def rank_features(summary: pd.DataFrame) -> pd.DataFrame:
    """Give each indicator equal weight, sharing tied positions before averaging."""
    selection = summary["selection_frequency"].rank(method="average", ascending=False)
    top_k = summary["top_k_frequency"].rank(method="average", ascending=False)
    importance = summary["mean_abs_shap"].rank(method="average", ascending=False)
    return summary.assign(
        selection_rank=selection,
        top_k_rank=top_k,
        importance_rank=importance,
        mean_rank=(selection + top_k + importance) / 3,
    )


def select_features_by_importance(
    per_feature: pd.DataFrame, *, max_display: int
) -> pd.DataFrame:
    return per_feature.sort_values(["importance_rank", "feature"]).head(max_display)


def select_features_by_mean_rank(
    per_feature: pd.DataFrame, *, max_display: int
) -> pd.DataFrame:
    return per_feature.sort_values(["mean_rank", "feature"]).head(max_display)
