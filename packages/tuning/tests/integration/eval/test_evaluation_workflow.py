from unittest.mock import Mock, patch

import pytest

from covid_common.data import load_and_split_data
from covid_tuning.eval import TuningEvaluationSpec
from covid_tuning.eval.tracking import TuningEvaluationTracker
from covid_tuning.evaluation_workflow import EvaluationWorkflow
from covid_tuning.shap_stability import ShapStabilitySpec
from covid_tuning.shap_stability.tracking import ShapStabilityTracker
from covid_tuning.shap_stability.visualization import ShapPlotSpec, ShapStabilityFigures


def test_workflow_reuses_evaluation_rows_and_counts_all_outer_folds(
    evaluation_spec: TuningEvaluationSpec,
) -> None:
    evaluation_tracker = Mock(spec=TuningEvaluationTracker)
    stability_tracker = Mock(spec=ShapStabilityTracker)
    workflow = EvaluationWorkflow(evaluation_tracker, stability_tracker)
    stability_spec = ShapStabilitySpec(top_k=2)

    with (
        patch(
            "covid_tuning.evaluation_workflow.load_and_split_data",
            wraps=load_and_split_data,
        ) as load,
        patch("covid_tuning.evaluation_workflow.evaluate_tuning") as evaluate,
        patch("covid_tuning.evaluation_workflow.calculate_shap_stability") as analyze,
        patch.object(ShapStabilityFigures, "from_result") as render,
    ):
        workflow.run(evaluation_spec, stability_spec)

    load.assert_called_once_with(evaluation_spec.inner.data_path)
    evaluate.assert_called_once()
    X = evaluate.call_args.kwargs["X"]
    analyze.assert_called_once_with(evaluate.return_value, X, stability_spec)
    stability_tracker.track_result.assert_called_once_with(analyze.return_value)
    render.assert_called_once_with(
        analyze.return_value, ShapPlotSpec(top_k=2, n_folds=6)
    )
    stability_tracker.track_figures.assert_called_once_with(render.return_value)


def test_workflow_skips_shap_when_disabled(
    evaluation_spec: TuningEvaluationSpec,
) -> None:
    stability_tracker = Mock(spec=ShapStabilityTracker)
    workflow = EvaluationWorkflow(Mock(spec=TuningEvaluationTracker), stability_tracker)

    with (
        patch("covid_tuning.evaluation_workflow.evaluate_tuning") as evaluate,
        patch("covid_tuning.evaluation_workflow.calculate_shap_stability") as analyze,
    ):
        workflow.run(evaluation_spec)

    evaluate.assert_called_once()
    analyze.assert_not_called()
    assert not stability_tracker.mock_calls


def test_failed_evaluation_stops_before_shap(
    evaluation_spec: TuningEvaluationSpec,
) -> None:
    workflow = EvaluationWorkflow(
        Mock(spec=TuningEvaluationTracker), Mock(spec=ShapStabilityTracker)
    )
    with (
        patch(
            "covid_tuning.evaluation_workflow.evaluate_tuning",
            side_effect=RuntimeError("evaluation failed"),
        ),
        patch("covid_tuning.evaluation_workflow.calculate_shap_stability") as analyze,
        pytest.raises(RuntimeError, match="evaluation failed"),
    ):
        workflow.run(evaluation_spec, ShapStabilitySpec())

    analyze.assert_not_called()


def test_workflow_records_tables_before_rendering_fails(
    evaluation_spec: TuningEvaluationSpec,
) -> None:
    stability_tracker = Mock(spec=ShapStabilityTracker)
    workflow = EvaluationWorkflow(Mock(spec=TuningEvaluationTracker), stability_tracker)

    with (
        patch("covid_tuning.evaluation_workflow.evaluate_tuning"),
        patch("covid_tuning.evaluation_workflow.calculate_shap_stability") as analyze,
        patch.object(
            ShapStabilityFigures,
            "from_result",
            side_effect=RuntimeError("drawing failed"),
        ),
        pytest.raises(RuntimeError, match="drawing failed"),
    ):
        workflow.run(evaluation_spec, ShapStabilitySpec())

    stability_tracker.track_result.assert_called_once_with(analyze.return_value)
    stability_tracker.track_figures.assert_not_called()
