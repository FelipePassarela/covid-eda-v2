from pathlib import Path

from omegaconf import DictConfig
from sklearn.model_selection import RepeatedStratifiedKFold

from covid_common.pipeline import build_pipeline_from_config

from .spec import ThresholdTuningSpec, TrainingSpec


def training_spec_from_config(config: DictConfig) -> TrainingSpec:
    return TrainingSpec(
        model=build_pipeline_from_config(config),
        data_path=Path(config.train_data_path),
        model_output_path=Path(config.output_path),
        threshold_tuning=_threshold_tuning_spec(config)
        if config.tune_threshold
        else None,
    )


def _threshold_tuning_spec(config: DictConfig) -> ThresholdTuningSpec:
    settings = config.threshold_cv
    cv = RepeatedStratifiedKFold(
        n_splits=settings.n_splits,
        n_repeats=settings.n_repeats,
        random_state=config.seed,
    )
    return ThresholdTuningSpec(
        scoring=config.tuning_scoring, cv=cv, n_jobs=settings.n_jobs
    )
