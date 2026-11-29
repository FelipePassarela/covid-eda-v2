import pandas as pd


def select_features_by_frequency(
    per_feature: pd.DataFrame, *, max_display: int
) -> pd.DataFrame:
    return per_feature.sort_values(
        ["top_k_frequency", "selection_frequency", "feature"],
        ascending=[False, False, True],
    ).head(max_display)


def select_features_by_importance(
    per_feature: pd.DataFrame, *, max_display: int
) -> pd.DataFrame:
    return per_feature.sort_values(
        ["mean_abs_shap", "feature"], ascending=[False, True]
    ).head(max_display)
