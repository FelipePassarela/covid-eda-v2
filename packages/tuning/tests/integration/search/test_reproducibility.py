import pandas as pd
from omegaconf import DictConfig

from covid_common.data import split_features_and_target
from covid_tuning.search.tuning import build_optuna_search
from covid_tuning.search.tuning_spec_factory import tuning_spec_from_config


def test_same_seed_repeats_folds(
    standalone_tuning_config: DictConfig, classification_df: pd.DataFrame
) -> None:
    standalone_tuning_config.seed = 73
    X, y = split_features_and_target(classification_df)
    first = tuning_spec_from_config(standalone_tuning_config)
    second = tuning_spec_from_config(standalone_tuning_config)

    first_folds = [test.tolist() for _, test in first.cv.split(X, y)]
    second_folds = [test.tolist() for _, test in second.cv.split(X, y)]

    assert first_folds == second_folds


def test_same_seed_repeats_serial_trials(
    standalone_tuning_config: DictConfig, classification_df: pd.DataFrame
) -> None:
    standalone_tuning_config.seed = 73
    standalone_tuning_config.search.n_jobs = 1
    standalone_tuning_config.search.n_searches = 4
    X, y = split_features_and_target(classification_df)
    first = tuning_spec_from_config(standalone_tuning_config)
    second = tuning_spec_from_config(standalone_tuning_config)

    first_search = build_optuna_search(first).fit(X, y)
    second_search = build_optuna_search(second).fit(X, y)

    first_trial_params = [trial.params for trial in first_search.trials_]
    second_trial_params = [trial.params for trial in second_search.trials_]
    assert first_trial_params == second_trial_params
