import pandas as pd

from covid_common.data import load_and_split_data
from covid_common.pipeline import load_pipeline
from covid_model.eval.context import EvaluationContext
from covid_model.eval.result import EvaluationResult
from covid_model.eval.spec import EvaluationSpec
from covid_model.eval.tracking import EvaluationTracker


def evaluate(spec: EvaluationSpec, tracker: EvaluationTracker) -> EvaluationResult:
    tracker.track_spec(spec)

    X, y = load_and_split_data(spec.data_path)
    context = EvaluationContext(X, y, pipeline=load_pipeline(spec.pipeline_path))
    result = _evaluate_pipeline(context)

    tracker.track_context(context)
    tracker.track_result(result)
    return result


def _evaluate_pipeline(ctx: EvaluationContext) -> EvaluationResult:
    X, y = ctx.X, ctx.y
    pipeline = ctx.pipeline

    y_pred = pipeline.predict(X)
    y_score = pipeline.predict_proba(X)[:, 1]

    return EvaluationResult.from_predictions(
        y_true=y,
        y_pred=pd.Series(y_pred, index=y.index),
        y_score=pd.Series(y_score, index=y.index),
    )
