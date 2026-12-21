from pathlib import Path
from unittest.mock import MagicMock, call, patch

import numpy as np
import pandas as pd
import pytest
from imblearn.pipeline import Pipeline
from typer.testing import CliRunner

from covid_common.feature import TARGET
from covid_model.cli import app
from covid_model.eval import EvaluationSpec, evaluate
from covid_model.eval.context import EvaluationContext
from covid_model.eval.result import EvaluationResult
from covid_model.eval.tracking import EvaluationTracker, WandBEvaluationTracker


def test_evaluate_tracks_inputs_and_results_in_order(
    evaluated_tracker: MagicMock, pipeline_path: Path, data_path: Path
) -> None:
    evaluated_tracker.track_spec.assert_called_once_with(
        EvaluationSpec(pipeline_path, data_path)
    )
    evaluated_tracker.track_context.assert_called_once()
    evaluated_tracker.track_result.assert_called_once()
    tracked_events = [event[0] for event in evaluated_tracker.mock_calls]
    assert tracked_events == ["track_spec", "track_context", "track_result"]


def test_evaluate_loads_data_and_fitted_pipeline(
    evaluated_tracker: MagicMock,
    fitted_pipeline: Pipeline,
    classification_df: pd.DataFrame,
) -> None:
    context: EvaluationContext = evaluated_tracker.track_context.call_args.args[0]
    expected_features = classification_df.drop(columns=TARGET)
    expected_target = classification_df[TARGET]

    pd.testing.assert_frame_equal(context.X, expected_features)
    pd.testing.assert_series_equal(context.y, expected_target)
    np.testing.assert_array_equal(
        context.pipeline.predict(expected_features),
        fitted_pipeline.predict(expected_features),
    )


def test_evaluate_returns_predictions_and_positive_class_scores(
    pipeline_path: Path,
    data_path: Path,
    capsys: pytest.CaptureFixture[str],
    fitted_pipeline: Pipeline,
    classification_df: pd.DataFrame,
) -> None:
    tracker = MagicMock(spec=EvaluationTracker)
    result = evaluate(EvaluationSpec(pipeline_path, data_path), tracker)
    tracker.track_result.assert_called_once_with(result)
    assert capsys.readouterr().out == ""
    features = classification_df.drop(columns=TARGET)
    expected_target = classification_df[TARGET]
    expected_predictions = pd.Series(
        fitted_pipeline.predict(features), index=expected_target.index
    )
    expected_scores = pd.Series(
        fitted_pipeline.predict_proba(features)[:, 1], index=expected_target.index
    )

    pd.testing.assert_series_equal(result.y_true, expected_target)
    pd.testing.assert_series_equal(result.y_pred, expected_predictions)
    assert result.y_score is not None
    pd.testing.assert_series_equal(result.y_score, expected_scores)


def test_wandb_reports_negative_mcc_and_secondary_scores() -> None:
    result = EvaluationResult.from_predictions(pd.Series([0, 1]), pd.Series([1, 0]))
    run = MagicMock(summary={})
    with (
        patch("wandb.init", return_value=run),
        patch("wandb.plot.confusion_matrix"),
        WandBEvaluationTracker("dummy", {}) as tracker,
    ):
        tracker.track_result(result)

    assert run.summary["result/matthews_corrcoef"] == -1
    assert run.summary["result/f1"] == 0


def test_eval_cli_prints_metrics_and_confusion_matrix(
    pipeline_path: Path, data_path: Path
) -> None:
    run = MagicMock(config={}, summary={})
    with (
        patch("covid_model.cli.configure_logging"),
        patch("wandb.init", return_value=run),
        patch("wandb.plot.confusion_matrix"),
    ):
        invocation = CliRunner().invoke(
            app, ["eval", str(pipeline_path), "--data-path", str(data_path)]
        )

    assert invocation.exit_code == 0, invocation.exception
    assert run.config["pipeline/path"] == str(pipeline_path)
    assert run.config["data/path"] == str(data_path)
    run.finish.assert_called_once()
    output = invocation.output
    assert output.splitlines()[1].split() == [
        "matthews_corrcoef",
        "balanced_accuracy",
        "roc_auc",
        "recall",
        "precision",
        "f1",
    ]
    for label in (
        "Evaluation scores:",
        "Confusion matrix:",
        "actual_negative",
        "actual_positive",
        "predicted_negative",
        "predicted_positive",
    ):
        assert label in output


@pytest.mark.parametrize("missing_file", ["pipeline", "data"])
def test_evaluate_propagates_missing_file_errors_without_tracking_results(
    pipeline_path: Path, data_path: Path, missing_file: str
) -> None:
    if missing_file == "pipeline":
        pipeline_path = pipeline_path.with_name("missing.pkl")
    else:
        data_path = data_path.with_name("missing.csv")
    tracker = MagicMock(spec=EvaluationTracker)

    with pytest.raises(FileNotFoundError):
        evaluate(EvaluationSpec(pipeline_path, data_path), tracker)

    assert tracker.mock_calls == [
        call.track_spec(EvaluationSpec(pipeline_path, data_path))
    ]


def test_evaluate_rejects_data_without_target(
    pipeline_path: Path, data_path: Path, classification_df: pd.DataFrame
) -> None:
    classification_df.drop(columns=TARGET).to_csv(data_path, index=False)
    tracker = MagicMock(spec=EvaluationTracker)

    with pytest.raises(KeyError, match=TARGET):
        evaluate(EvaluationSpec(pipeline_path, data_path), tracker)

    tracker.track_context.assert_not_called()
    tracker.track_result.assert_not_called()
