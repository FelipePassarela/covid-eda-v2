"""Coordinate nested evaluation and optional SHAP stability analysis."""

import pandas as pd

from covid_common.data import load_and_split_data
from covid_tuning.eval import (
    TuningEvaluationResult,
    TuningEvaluationSpec,
    evaluate_tuning,
)
from covid_tuning.eval.tracking import TuningEvaluationTracker
from covid_tuning.shap_stability import ShapStabilitySpec, calculate_shap_stability
from covid_tuning.shap_stability.tracking import ShapStabilityTracker
from covid_tuning.shap_stability.visualization import ShapPlotSpec, ShapStabilityFigures


class EvaluationWorkflow:
    def __init__(
        self,
        evaluation_tracker: TuningEvaluationTracker,
        stability_tracker: ShapStabilityTracker,
    ) -> None:
        self._evaluation_tracker = evaluation_tracker
        self._stability_tracker = stability_tracker

    def run(
        self,
        spec: TuningEvaluationSpec,
        stability_spec: ShapStabilitySpec | None = None,
    ) -> None:
        # Fold indices refer to positions in this exact input frame.
        X, y = load_and_split_data(spec.inner.data_path)
        evaluation = evaluate_tuning(spec, self._evaluation_tracker, X=X, y=y)
        if stability_spec is None:
            return

        self._analyze_stability(
            evaluation, X, stability_spec, n_folds=spec.outer_cv.get_n_splits()
        )

    def _analyze_stability(
        self,
        evaluation: TuningEvaluationResult,
        X: pd.DataFrame,
        spec: ShapStabilitySpec,
        *,
        n_folds: int,
    ) -> None:
        stability = calculate_shap_stability(evaluation, X, spec)
        self._stability_tracker.track_result(stability)

        plot_spec = ShapPlotSpec(top_k=spec.top_k, n_folds=n_folds)
        figures = ShapStabilityFigures.from_result(stability, plot_spec)
        self._stability_tracker.track_figures(figures)
