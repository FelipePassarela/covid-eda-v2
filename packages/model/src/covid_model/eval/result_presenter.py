import pandas as pd

from covid_model.eval.result import EvaluationResult


def present_evaluation_result(result: EvaluationResult) -> None:
    scores = pd.DataFrame([result.scores]).round(3)
    conf_matrix = _confusion_matrix_to_dataframe(result)

    print("Evaluation scores:\n", scores.to_string(index=False))
    print("\nConfusion matrix:\n", conf_matrix)


def _confusion_matrix_to_dataframe(result: EvaluationResult) -> pd.DataFrame:
    return pd.DataFrame(
        result.confusion_matrix,
        index=["actual_negative", "actual_positive"],
        columns=["predicted_negative", "predicted_positive"],
    )
