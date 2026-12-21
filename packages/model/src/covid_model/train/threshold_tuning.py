import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.model_selection import TunedThresholdClassifierCV

from .spec import ThresholdTuningSpec


def fit_with_threshold_tuning(
    model: Pipeline, X: pd.DataFrame, y: pd.Series, spec: ThresholdTuningSpec
) -> TunedThresholdClassifierCV:
    tuned_model = TunedThresholdClassifierCV(
        estimator=model,
        scoring=spec.scoring,
        cv=spec.cv,
        n_jobs=spec.n_jobs,
        store_cv_results=True,
    )
    tuned_model.fit(X, y)
    return tuned_model
