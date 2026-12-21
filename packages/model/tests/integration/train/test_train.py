from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

from hydra import compose, initialize_config_module
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, TunedThresholdClassifierCV
from sklearn.utils.validation import check_is_fitted

from covid_common.feature import ColumnDropper
from covid_common.pipeline import load_pipeline
from covid_model.train import ThresholdTuningSpec, TrainingSpec, train
from covid_model.train.spec_factory import training_spec_from_config


def test_training_config_builds_shared_pipeline(data_path: Path) -> None:
    model_output_path = Path("models/test.joblib")
    with initialize_config_module(config_module="covid_model.conf", version_base=None):
        config = compose(
            config_name="train",
            overrides=[
                "pipeline=logistic-regression",
                f"output_path={model_output_path.as_posix()}",
            ],
        )
    config.dataset.path = str(data_path)

    spec = training_spec_from_config(config)

    assert spec.threshold_tuning is None
    assert spec.data_path == data_path
    assert spec.model_output_path == model_output_path
    assert isinstance(spec.model.named_steps["column_dropper"], ColumnDropper)
    assert isinstance(spec.model.named_steps["classifier"], LogisticRegression)


def test_threshold_config_preserves_defaults_and_accepts_overrides() -> None:
    with initialize_config_module(config_module="covid_model.conf", version_base=None):
        config = compose(
            config_name="train",
            overrides=["tune_threshold=true", "output_path=model.pkl"],
        )

    tuning = training_spec_from_config(config).threshold_tuning
    assert tuning is not None
    assert tuning.scoring == "matthews_corrcoef"
    assert tuning.cv.get_n_splits() == 25
    assert tuning.cv.random_state == 42
    assert tuning.n_jobs == -1

    config.tuning_scoring = "f1"
    config.threshold_cv.n_splits = 3
    config.threshold_cv.n_repeats = 2
    config.threshold_cv.n_jobs = 1
    config.seed = 7
    custom = training_spec_from_config(config).threshold_tuning
    assert custom is not None
    assert custom.scoring == "f1"
    assert custom.cv.get_n_splits() == 6
    assert custom.cv.random_state == 7
    assert custom.n_jobs == 1


def test_train_saves_fitted_pipeline_without_threshold_tuning(
    spec: TrainingSpec, tracker: MagicMock
) -> None:
    train(spec, tracker)

    saved_model = _assert_saved_model_is_fitted(spec.model_output_path)
    assert isinstance(saved_model, Pipeline)
    assert isinstance(saved_model.named_steps["clf"], LogisticRegression)
    tracker.track_data.assert_called_once()
    tracker.track_threshold_tuning.assert_not_called()
    tracker.track_model.assert_called_once_with(spec.model_output_path)


def test_train_saves_and_tracks_tuned_threshold(
    spec: TrainingSpec, tracker: MagicMock
) -> None:
    tuning = ThresholdTuningSpec(
        scoring="matthews_corrcoef",
        cv=RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=42),
        n_jobs=1,
    )
    train(replace(spec, threshold_tuning=tuning), tracker)

    saved_model = _assert_saved_model_is_fitted(spec.model_output_path)
    assert isinstance(saved_model, TunedThresholdClassifierCV)
    assert saved_model.scoring == tuning.scoring
    assert isinstance(saved_model.cv, RepeatedStratifiedKFold)
    assert saved_model.cv.get_n_splits() == 6
    assert saved_model.n_jobs == 1
    _assert_model_threshold_is_tuned(saved_model)
    tracker.track_data.assert_called_once()
    tracker.track_threshold_tuning.assert_called_once()
    assert tracker.track_threshold_tuning.call_args.args[1] == tuning.scoring
    tracker.track_model.assert_called_once_with(spec.model_output_path)


def _assert_saved_model_is_fitted(
    model_path: Path,
) -> Pipeline | TunedThresholdClassifierCV:
    assert model_path.exists()
    saved_model = load_pipeline(model_path)
    check_is_fitted(saved_model)
    return saved_model


def _assert_model_threshold_is_tuned(model: TunedThresholdClassifierCV) -> None:
    assert 0.0 <= model.best_threshold_ <= 1.0
    assert model.best_score_ is not None
    assert model.cv_results_ is not None
