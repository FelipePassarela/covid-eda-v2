from unittest.mock import Mock

import optuna
import pytest
from optuna.distributions import BaseDistribution, CategoricalDistribution
from optuna.trial import TrialState, create_trial
from optuna_integration import OptunaSearchCV
from sklearn.dummy import DummyClassifier


@pytest.fixture()
def search_with_failed_trial() -> Mock:
    study = optuna.create_study(direction="maximize")
    distributions: dict[str, BaseDistribution] = {
        "classifier__strategy": CategoricalDistribution(["prior", "uniform"])
    }
    study.add_trial(
        create_trial(
            params={"classifier__strategy": "prior"},
            distributions=distributions,
            state=TrialState.FAIL,
        )
    )
    study.add_trial(
        create_trial(
            params={"classifier__strategy": "uniform"},
            distributions=distributions,
            value=0.75,
            user_attrs={
                "mean_test_score": 0.75,
                "std_test_score": 0.05,
                "mean_train_score": 0.8,
                "std_train_score": 0.02,
            },
        )
    )
    return Mock(
        spec=OptunaSearchCV,
        trials_=study.trials,
        return_train_score=True,
        best_params_=study.best_params,
        best_score_=study.best_value,
        best_estimator_=DummyClassifier(),
    )
