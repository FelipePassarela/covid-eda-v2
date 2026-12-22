from dataclasses import dataclass

import pandas as pd
from imblearn.pipeline import Pipeline
from shap import Explanation


@dataclass(frozen=True)
class ExplainingResult:
    X_foreground: pd.DataFrame
    X_background: pd.DataFrame
    pipeline: Pipeline
    explanation: Explanation
    importances: pd.DataFrame
