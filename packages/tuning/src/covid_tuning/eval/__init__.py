"""Evaluate tuning procedures with nested cross-validation.

Use covid_model.eval to evaluate a final fitted model.
"""

from .result import OuterFoldResult, TuningEvaluationResult
from .tuning_evaluation import evaluate_tuning
from .tuning_evaluation_spec import TuningEvaluationSpec

__all__ = [
    "OuterFoldResult",
    "TuningEvaluationResult",
    "TuningEvaluationSpec",
    "evaluate_tuning",
]
