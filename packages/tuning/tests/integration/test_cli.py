import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from typer.testing import CliRunner

from covid_tuning.cli import app

EVALUATION_LOG_KEYS = {
    "result/outer_cv_report",
    "result/accumulated_confusion_matrix",
    "result/normalized_confusion_matrix",
}


@pytest.mark.parametrize("command", ["tune", "eval-tune"])
def test_tuning_subcommands_pass_overrides_and_config_flag_to_hydra(
    command: str,
) -> None:
    arguments = [command, "dataset=interim", "--cfg=job"]
    original_argv = sys.argv

    result = CliRunner().invoke(app, arguments, prog_name="covid-tuning")

    assert result.exit_code == 0, result.output
    assert "path: data/interim/train.csv" in result.output
    assert sys.argv is original_argv


@pytest.mark.parametrize(
    ("shap_overrides", "expected_log_groups"),
    [
        pytest.param(
            ["shap_stability.enabled=false"],
            [EVALUATION_LOG_KEYS],
            id="disabled",
        ),
        pytest.param(
            ["shap_stability.top_k=2"],
            [
                EVALUATION_LOG_KEYS,
                {
                    "result/shap_stability/per_fold",
                    "result/shap_stability/per_feature",
                },
                {
                    "result/shap_stability/feature_frequencies",
                    "result/shap_stability/importance_ranking",
                    "result/shap_stability/combined_ranking",
                    "result/shap_stability/feature_importance",
                    "result/shap_stability/fold_heatmap",
                    "result/shap_stability/sample_beeswarm",
                },
            ],
            id="enabled-by-default",
        ),
    ],
)
def test_eval_tune_logs_shap_results_in_the_evaluation_run_when_enabled(
    data_path: Path,
    tmp_path: Path,
    shap_overrides: list[str],
    expected_log_groups: list[set[str]],
) -> None:
    hydra_run_dir = tmp_path / "hydra"
    arguments = [
        "eval-tune",
        f"dataset.path='{data_path.as_posix()}'",
        f"hydra.run.dir='{hydra_run_dir.as_posix()}'",
        "hydra/job_logging=stdout",
        "search.n_searches=1",
        "search.n_splits=2",
        "search.scoring=[balanced_accuracy]",
        "search.pipeline.preprocessor.order=[]",
        "outer_cv.n_splits=2",
        "outer_cv.n_repeats=1",
        "outer_cv.n_jobs=1",
        *shap_overrides,
    ]
    run = Mock(config={}, summary={})

    with (
        patch("covid_tuning.cli.configure_logging"),
        patch("wandb.init", return_value=run) as init,
    ):
        result = CliRunner().invoke(app, arguments, prog_name="covid-tuning")

    assert result.exit_code == 0, result.output
    init.assert_called_once()
    logged_groups = [set(call.args[0]) for call in run.log.call_args_list]
    assert logged_groups == expected_log_groups
    report = run.log.call_args_list[0].args[0]["result/outer_cv_report"]
    for key in ("tn", "fp", "fn", "tp"):
        column = report.columns.index(f"test_{key}")
        assert run.summary[f"result/{key}"] == sum(row[column] for row in report.data)
    run.finish.assert_called_once()
