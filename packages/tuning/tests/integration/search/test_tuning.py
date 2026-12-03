from collections.abc import Mapping
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
from imblearn.pipeline import Pipeline
from omegaconf import DictConfig
from optuna_integration import OptunaSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.utils.validation import check_is_fitted

from covid_tuning import TuningResult, TuningSpec, tune
from covid_tuning.search.tuning_spec_factory import tuning_spec_from_config


def test_tune_succeeds_with_synthetic_data(spec: TuningSpec) -> None:
    result = tune(spec, tracker=MagicMock())
    _assert_result(result, spec)


def test_tune_uses_configured_cv(standalone_tuning_config: DictConfig) -> None:
    spec = tuning_spec_from_config(standalone_tuning_config)

    search_options = _run_tune_and_capture_search_options(spec)

    assert search_options["cv"] is spec.cv
    assert spec.cv.get_n_splits() == 6


def test_tune_uses_configured_parallelism(standalone_tuning_config: DictConfig) -> None:
    spec = tuning_spec_from_config(standalone_tuning_config)

    search_options = _run_tune_and_capture_search_options(spec)

    assert search_options["n_jobs"] == 2


def test_tune_uses_configured_seed(standalone_tuning_config: DictConfig) -> None:
    seed = 73
    standalone_tuning_config.seed = seed
    spec = tuning_spec_from_config(standalone_tuning_config)
    classifier = spec.pipeline.named_steps.classifier

    search_options = _run_tune_and_capture_search_options(spec)

    assert classifier.random_state == seed
    assert spec.cv.random_state == seed
    assert search_options["random_state"] == seed


def _run_tune_and_capture_search_options(spec: TuningSpec) -> Mapping[str, Any]:
    with patch(
        "covid_tuning.search.tuning.OptunaSearchCV", wraps=OptunaSearchCV
    ) as optuna_search:
        tune(spec, tracker=MagicMock())

    optuna_search.assert_called_once()
    return optuna_search.call_args.kwargs


def _assert_result(result: TuningResult, spec: TuningSpec) -> None:
    check_is_fitted(result.best_estimator)
    assert isinstance(result.best_estimator, Pipeline)
    _assert_pipeline_structure(result.best_estimator)

    assert result.best_params["clf__strategy"] in ["most_frequent", "stratified"]
    assert 0.0 <= result.best_score <= 1.0

    assert isinstance(result.cv_report, pd.DataFrame)
    assert len(result.cv_report) == spec.n_searches
    assert f"mean_test_{spec.scoring[0]}" in result.cv_report.columns


def _assert_pipeline_structure(pipeline: Pipeline) -> None:
    assert isinstance(pipeline.named_steps["clf"], DummyClassifier)
