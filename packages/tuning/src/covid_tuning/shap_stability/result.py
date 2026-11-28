from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ShapStabilityResult:
    """Feature importances by outer fold and their summary by feature."""

    per_fold: pd.DataFrame
    per_feature: pd.DataFrame
