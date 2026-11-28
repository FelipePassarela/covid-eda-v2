from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ShapStabilityResult:
    """Feature importances by fold and feature, plus signed SHAP by sample."""

    per_fold: pd.DataFrame
    per_feature: pd.DataFrame
    per_sample: pd.DataFrame
