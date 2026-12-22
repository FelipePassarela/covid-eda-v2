import pandas as pd
import pytest

from covid_tuning.shap_stability.ranking import rank_features
from covid_tuning.shap_stability.result import ShapStabilityResult


@pytest.fixture()
def stability_result() -> ShapStabilityResult:
    per_fold = pd.DataFrame(
        [
            (2, 1, "locus_c", 0.40, True),
            (1, 2, "locus_b", 0.02, True),
            (1, 2, "locus_a", 0.00, False),
            (1, 1, "locus_a", 0.30, True),
            (1, 1, "locus_b", 0.20, False),
            (2, 2, "locus_a", 0.60, True),
        ],
        columns=["repeat", "fold", "feature", "mean_abs_shap", "in_top_k"],
    )
    per_feature = pd.DataFrame(
        [
            ("locus_c", 1, 1, 0.25, 0.25, 0.40, float("nan")),
            ("locus_b", 2, 1, 0.50, 0.25, 0.11, 0.18 / 2**0.5),
            ("locus_a", 3, 2, 0.75, 0.50, 0.30, 0.30),
        ],
        columns=[
            "feature",
            "selected_folds",
            "top_k_folds",
            "selection_frequency",
            "top_k_frequency",
            "mean_abs_shap",
            "std_abs_shap",
        ],
    )
    per_feature["top_k_importance"] = [0.40 / 4, 0.02 / 4, (0.30 + 0.60) / 4]
    per_sample = pd.DataFrame(
        [
            (0, "locus_a", -0.20, 2, 15.0),
            (1, "locus_a", 0.00, 2, float("nan")),
            (2, "locus_a", 0.15, 1, 2.0),
            (1, "locus_b", 0.12, 1, 10.0),
            (2, "locus_b", -0.04, 1, 3.0),
            (0, "locus_c", 0.40, 1, 0.0),
        ],
        columns=[
            "sample_position",
            "feature",
            "mean_shap",
            "n_explanations",
            "feature_value",
        ],
    )
    return ShapStabilityResult(
        per_fold=per_fold,
        per_feature=rank_features(per_feature),
        per_sample=per_sample,
    )
