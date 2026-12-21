from typing import Protocol

from covid_model.eval.context import EvaluationContext
from covid_model.eval.result import EvaluationResult
from covid_model.eval.spec import EvaluationSpec


class EvaluationTracker(Protocol):
    def track_spec(self, spec: EvaluationSpec) -> None:
        pass

    def track_context(self, context: EvaluationContext) -> None:
        pass

    def track_result(self, result: EvaluationResult) -> None:
        pass
