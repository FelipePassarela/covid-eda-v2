import pandas as pd
from imblearn.pipeline import Pipeline
from loguru import logger
from sklearn.model_selection import TunedThresholdClassifierCV

from covid_common.data import load_and_split_data
from covid_common.pipeline import save_pipeline

from .spec import TrainingSpec
from .threshold_tuning import fit_with_threshold_tuning
from .tracking import TrainingTracker


def train(spec: TrainingSpec, tracker: TrainingTracker) -> None:
    logger.info("Training model: {}", spec.model)
    X, y = load_and_split_data(spec.data_path)
    tracker.track_data(X, y)

    trained_model = _fit_model(spec, X, y, tracker)
    save_pipeline(trained_model, spec.model_output_path)
    tracker.track_model(spec.model_output_path)


def _fit_model(
    spec: TrainingSpec, X: pd.DataFrame, y: pd.Series, tracker: TrainingTracker
) -> Pipeline | TunedThresholdClassifierCV:
    tuning = spec.threshold_tuning
    if tuning is None:
        return spec.model.fit(X, y)

    logger.info("Threshold tuning scoring: {}", tuning.scoring)
    model = fit_with_threshold_tuning(spec.model, X, y, tuning)
    tracker.track_threshold_tuning(model, tuning.scoring)
    logger.info(
        "Best cross-validated {}: {:.4f}",
        tuning.scoring.replace("_", " "),
        model.best_score_,
    )
    logger.info("Selected decision threshold: {:.4f}", model.best_threshold_)
    return model
