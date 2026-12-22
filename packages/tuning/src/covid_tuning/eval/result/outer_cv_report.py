from typing import Any, cast

import pandas as pd

from covid_tuning.common.cv_report import FittedSearchCV
from covid_tuning.eval.result.confusion_matrix import ConfusionMatrix

_COUNT_COLUMNS = ["test_tn", "test_fp", "test_fn", "test_tp"]


class OuterCVReport:
    def __init__(self, cross_validated_scores: dict[str, Any]) -> None:
        self._validate_cv_scores(cross_validated_scores)
        self._cv_scores = pd.DataFrame(cross_validated_scores)
        self._test_metrics = self._cv_scores.filter(like="test_").drop(
            columns=_COUNT_COLUMNS
        )

    @staticmethod
    def _validate_cv_scores(cross_validated_scores: dict[str, Any]) -> None:
        if "estimator" not in cross_validated_scores:
            raise ValueError(
                "OuterCVReport requires cross_validate(..., return_estimator=True)"
            )
        if not all(
            isinstance(est, FittedSearchCV)
            for est in cross_validated_scores["estimator"]
        ):
            raise ValueError(
                "All estimators must be instances of SearchCV — "
                "did you forget to pass a Search object as the inner CV in cross_validate()?"
            )

    def to_dataframe(self) -> pd.DataFrame:
        df = self._cv_scores.drop(columns=["estimator"])
        df["params"] = pd.Series(self.params_per_fold(), index=df.index)
        return df

    def accumulated_confusion_matrix(self) -> ConfusionMatrix:
        totals = self._cv_scores[_COUNT_COLUMNS].sum()
        return ConfusionMatrix(
            true_negatives=int(totals["test_tn"]),
            false_positives=int(totals["test_fp"]),
            false_negatives=int(totals["test_fn"]),
            true_positives=int(totals["test_tp"]),
        )

    def mean_test_scores(self) -> dict[str, float]:
        return _scores_as_dict(self._test_metrics.mean())

    def mean_train_scores(self) -> dict[str, float]:
        return _scores_as_dict(self._cv_scores.filter(like="train_").mean())

    def std_test_scores(self) -> dict[str, float]:
        return _scores_as_dict(self._test_metrics.std())

    def std_train_scores(self) -> dict[str, float]:
        return _scores_as_dict(self._cv_scores.filter(like="train_").std())

    def params_per_fold(self) -> list[dict[str, Any]]:
        return self._cv_scores["estimator"].apply(lambda est: est.best_params_).tolist()


def _scores_as_dict(scores: pd.Series) -> dict[str, float]:
    # cross_validate names score columns after the metrics and returns numeric scores.
    return cast(dict[str, float], scores.to_dict())
