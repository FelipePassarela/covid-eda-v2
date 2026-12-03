from typing import cast

import numpy as np
import pandas as pd
import shap
from shap import Explanation
from shap.maskers import Independent

from .model import ShapModel


def create_shap_explanation(
    X_background: pd.DataFrame,
    X_foreground: pd.DataFrame,
    model: ShapModel,
    *,
    seed: int | None = None,
) -> Explanation:
    masker = Independent(X_background, max_samples=len(X_background))
    explainer = shap.Explainer(model, masker=masker, seed=seed)
    explanation = explainer(X_foreground)
    return cast(Explanation, explanation)


def extract_background_from(
    X_foreground: pd.DataFrame,
    n_samples: int | None = None,
    *,
    random_state: int = 0,
) -> pd.DataFrame:
    if n_samples is None:
        return X_foreground
    return shap.sample(X_foreground, nsamples=n_samples, random_state=random_state)


def calculate_shap_importances(explanation: Explanation) -> pd.DataFrame:
    return (
        pd.DataFrame(
            {
                "feature": explanation.feature_names,
                "mean_abs_shap": np.abs(explanation.values).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
