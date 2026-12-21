from covid_common.pipeline import (
    load_and_transform_features,
    load_pipeline,
    split_pipeline,
)
from covid_common.shap import (
    calculate_shap_importances,
    create_shap_explanation,
    extract_background_from,
    model_for_shap,
)
from covid_model.explain.result import ExplainingResult
from covid_model.explain.spec import ExplainingSpec
from covid_model.explain.tracking import ExplainingTracker
from covid_model.explain.visualization import BeeswarmPlot


def explain(spec: ExplainingSpec, tracker: ExplainingTracker) -> ExplainingResult:
    tracker.track_spec(spec)
    result = _explain(spec)
    tracker.track_result(result)

    plot = BeeswarmPlot(max_display=spec.max_display)
    figure = plot.draw(result.explanation)
    tracker.track_beeswarm(figure)
    return result


def _explain(spec: ExplainingSpec) -> ExplainingResult:
    pipeline = load_pipeline(spec.pipeline_path)
    preprocessor, classifier = split_pipeline(pipeline)

    X_foreground = load_and_transform_features(spec.data_path, preprocessor)
    X_background = extract_background_from(X_foreground)

    shap_model = model_for_shap(classifier, positive_label=1)
    explanation = create_shap_explanation(X_background, X_foreground, shap_model)
    importances = calculate_shap_importances(explanation)

    return ExplainingResult(
        X_foreground=X_foreground,
        X_background=X_background,
        pipeline=pipeline,
        importances=importances,
        explanation=explanation,
    )
