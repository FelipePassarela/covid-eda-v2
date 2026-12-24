from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from catboost import CatBoostClassifier
from hydra import compose, initialize_config_module
from omegaconf import DictConfig
from optuna.distributions import IntDistribution
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from covid_common.feature import MRMRSelector
from covid_common.seed import RANDOM_STATE
from covid_tuning.eval import TuningEvaluationSpec
from covid_tuning.eval.tracking import WandBTuningEvaluationTracker
from covid_tuning.eval.tuning_evaluation_spec_factory import (
    tuning_evaluation_spec_from_config,
)
from covid_tuning.search.tuning import build_optuna_search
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


def test_default_searches_optimize_log_loss_and_keep_mcc(data_path: Path) -> None:
    with initialize_config_module(config_module="covid_tuning.conf", version_base=None):
        standalone = compose(config_name="tune")
        nested = compose(config_name="tuning-evaluation")
    standalone.dataset.path = nested.dataset.path = str(data_path)

    search = tuning_spec_from_config(standalone)
    inner = tuning_evaluation_spec_from_config(nested).inner

    assert search.scoring[:2] == ["neg_log_loss", "matthews_corrcoef"]
    assert "f1" in search.scoring
    assert inner.scoring == search.scoring
    assert build_optuna_search(search).scoring == "neg_log_loss"
    assert build_optuna_search(inner).scoring == "neg_log_loss"


@pytest.mark.parametrize(
    ("overrides", "objective"),
    [
        ([], "neg_log_loss"),
        (["search.scoring=[matthews_corrcoef,neg_log_loss]"], "matthews_corrcoef"),
    ],
)
def test_tracker_records_optuna_objective(
    data_path: Path, overrides: list[str], objective: str
) -> None:
    with initialize_config_module(config_module="covid_tuning.conf", version_base=None):
        config = compose(config_name="tuning-evaluation", overrides=overrides)
    config.dataset.path = str(data_path)
    spec = tuning_evaluation_spec_from_config(config)
    run = _track_evaluation_spec(spec)

    assert build_optuna_search(spec.inner).scoring == objective
    assert run.config["inner/search/primary_metric"] == objective


def _track_evaluation_spec(spec: TuningEvaluationSpec) -> Mock:
    run = Mock(config={})

    with (
        patch("wandb.init", return_value=run),
        WandBTuningEvaluationTracker(config={}) as tracker,
    ):
        tracker.track_spec(spec)

    return run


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
    assert standalone.optuna_seed == RANDOM_STATE

    assert isinstance(evaluation.inner.cv, StratifiedKFold)
    assert evaluation.inner.cv.get_n_splits() == 5
    assert getattr(evaluation.inner.cv, "shuffle", False)
    assert getattr(evaluation.inner.cv, "random_state", None) == RANDOM_STATE
    assert evaluation.inner.optuna_seed == RANDOM_STATE

    assert isinstance(evaluation.outer_cv, RepeatedStratifiedKFold)
    assert evaluation.outer_cv.get_n_splits() == 30
    assert getattr(evaluation.outer_cv, "random_state", None) == RANDOM_STATE


def test_evaluation_tracker_records_effective_cross_validation(
    nested_tuning_config: DictConfig,
) -> None:
    seed = 73
    nested_tuning_config.seed = seed
    spec = tuning_evaluation_spec_from_config(nested_tuning_config)
    run = _track_evaluation_spec(spec)

    serialized_inner_cv = spec.inner.as_serializable()["cv"]
    assert serialized_inner_cv == repr(spec.inner.cv)
    assert run.config["inner/search/primary_metric"] == "balanced_accuracy"
    assert run.config["inner/search/cv"] == serialized_inner_cv
    assert run.config["inner/search/n_splits"] == 2
    assert run.config["inner/search/n_fold_repeats"] == 1
    assert run.config["inner/search/optuna_seed"] == seed
    assert run.config["outer/cv"] == repr(spec.outer_cv)
    assert run.config["outer/n_splits"] == 2
    assert run.config["outer/n_repeats"] == 2
