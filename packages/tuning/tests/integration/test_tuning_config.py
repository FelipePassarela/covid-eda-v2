from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from catboost import CatBoostClassifier
from hydra import compose, initialize_config_module
from omegaconf import DictConfig
from optuna.distributions import IntDistribution
from optuna_integration import OptunaSearchCV
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
)

from covid_common.constants import RANDOM_STATE
from covid_common.data import split_features_and_target
from covid_common.feature import MRMRSelector
from covid_tuning import tune
from covid_tuning.eval import evaluate_tuning
from covid_tuning.eval.tracking import WandBTuningEvaluationTracker
from covid_tuning.eval.tuning_evaluation_spec_factory import (
    tuning_evaluation_spec_from_config,
)
from covid_tuning.search.tuning_spec_factory import tuning_spec_from_config


def test_catboost_selectk_mrmr_preset_uses_fixed_mrmr_size(data_path: Path) -> None:
    with initialize_config_module(config_module="covid_tuning.conf", version_base=None):
        config = compose(
            config_name="tuning-evaluation", overrides=["search=catboost-selectk-mrmr"]
        )
    config.dataset.path = str(data_path)

    spec = tuning_evaluation_spec_from_config(config).inner
    steps = spec.pipeline.named_steps

    assert list(steps)[-4:] == ["filter", "selector", "sampler", "classifier"]
    assert isinstance(steps.filter, SelectKBest)
    assert isinstance(steps.selector, MRMRSelector)
    assert steps.selector.k == 50
    assert isinstance(steps.classifier, CatBoostClassifier)
    assert "selector__k" not in spec.param_distributions


def test_search_can_opt_into_the_selectk_distribution(data_path: Path) -> None:
    with initialize_config_module(config_module="covid_tuning.conf", version_base=None):
        config = compose(
            config_name="tune",
            overrides=[
                "search=catboost-selectk-mrmr",
                "+search/param_distributions/selector@search.param_distributions=selectk",
            ],
        )
    config.dataset.path = str(data_path)

    spec = tuning_spec_from_config(config)

    assert isinstance(spec.param_distributions["selector__k"], IntDistribution)


def test_tune_uses_configured_cv_and_parallelism(
    standalone_tuning_config: DictConfig,
) -> None:
    spec = tuning_spec_from_config(standalone_tuning_config)

    with patch(
        "covid_tuning.search.tuning.OptunaSearchCV", wraps=OptunaSearchCV
    ) as optuna_search:
        tune(spec, tracker=Mock())

    optuna_search.assert_called_once()
    search_options = optuna_search.call_args.kwargs
    assert search_options["n_jobs"] == 2
    assert search_options["cv"] is spec.cv
    assert spec.cv.get_n_splits() == 6


def test_eval_tune_uses_configured_cv_and_parallelism(
    nested_tuning_config: DictConfig,
    classification_df: pd.DataFrame,
) -> None:
    assert "n_fold_repeats" not in nested_tuning_config.search
    evaluation_spec = tuning_evaluation_spec_from_config(nested_tuning_config)
    X, y = split_features_and_target(classification_df)

    with patch(
        "covid_tuning.eval.tuning_evaluation.cross_validate", wraps=cross_validate
    ) as validate:
        result = evaluate_tuning(evaluation_spec, tracker=Mock(), X=X, y=y)

    validate.assert_called_once()
    inner_search, evaluated_X, evaluated_y = validate.call_args.args
    assert evaluated_X is X
    assert evaluated_y is y
    outer_options = validate.call_args.kwargs
    assert inner_search.n_jobs == 3
    assert inner_search.cv is evaluation_spec.inner.cv
    assert inner_search.cv.get_n_splits() == 2
    assert outer_options["n_jobs"] == 1
    assert outer_options["cv"] is evaluation_spec.outer_cv
    assert len(result.cv_report) == 4


def test_factories_preserve_default_cross_validation(data_path: Path) -> None:
    with initialize_config_module(config_module="covid_tuning.conf", version_base=None):
        standalone_config = compose(config_name="tune")
        evaluation_config = compose(config_name="tuning-evaluation")
    standalone_config.dataset.path = str(data_path)
    evaluation_config.dataset.path = str(data_path)

    standalone = tuning_spec_from_config(standalone_config)
    evaluation = tuning_evaluation_spec_from_config(evaluation_config)

    assert isinstance(standalone.cv, RepeatedStratifiedKFold)
    assert standalone.cv.get_n_splits() == 25
    assert getattr(standalone.cv, "random_state", None) == RANDOM_STATE

    assert isinstance(evaluation.inner.cv, StratifiedKFold)
    assert evaluation.inner.cv.get_n_splits() == 5
    assert getattr(evaluation.inner.cv, "shuffle", False)
    assert getattr(evaluation.inner.cv, "random_state", None) == RANDOM_STATE

    assert isinstance(evaluation.outer_cv, RepeatedStratifiedKFold)
    assert evaluation.outer_cv.get_n_splits() == 30
    assert getattr(evaluation.outer_cv, "random_state", None) == RANDOM_STATE


def test_evaluation_tracker_records_effective_cross_validation(
    nested_tuning_config: DictConfig,
) -> None:
    spec = tuning_evaluation_spec_from_config(nested_tuning_config)
    run = Mock(config={})

    with (
        patch("wandb.init", return_value=run),
        WandBTuningEvaluationTracker(config={}) as tracker,
    ):
        tracker.track_spec(spec)

    serialized_inner_cv = spec.inner.as_serializable()["cv"]
    assert serialized_inner_cv == repr(spec.inner.cv)
    assert run.config["inner/search/cv"] == serialized_inner_cv
    assert run.config["inner/search/n_splits"] == 2
    assert run.config["inner/search/n_fold_repeats"] == 1
    assert run.config["outer/cv"] == repr(spec.outer_cv)
    assert run.config["outer/n_splits"] == 2
    assert run.config["outer/n_repeats"] == 2
