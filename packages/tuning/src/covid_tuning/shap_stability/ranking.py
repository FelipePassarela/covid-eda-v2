import pandas as pd


def select_features_by_frequency(
    per_feature: pd.DataFrame, *, max_display: int
) -> pd.DataFrame:
    return per_feature.sort_values(
        ["top_k_frequency", "selection_frequency", "feature"],
        ascending=[False, False, True],
    ).head(max_display)


def rank_features(summary: pd.DataFrame) -> pd.DataFrame:
    """Report individual indicator ranks with shared positions for ties."""
    selection = summary["selection_frequency"].rank(method="average", ascending=False)
    top_k = summary["top_k_frequency"].rank(method="average", ascending=False)
    importance = summary["mean_abs_shap"].rank(method="average", ascending=False)
    return summary.assign(
        selection_rank=selection,
        top_k_rank=top_k,
        importance_rank=importance,
    )


def select_features_by_importance(
    per_feature: pd.DataFrame, *, max_display: int
) -> pd.DataFrame:
    return per_feature.sort_values(["importance_rank", "feature"]).head(max_display)


def select_features_by_top_k_importance(
    per_feature: pd.DataFrame, *, max_display: int
) -> pd.DataFrame:
    return per_feature.sort_values(
        ["top_k_importance", "top_k_frequency", "selection_frequency", "feature"],
        ascending=[False, False, False, True],
    ).head(max_display)
