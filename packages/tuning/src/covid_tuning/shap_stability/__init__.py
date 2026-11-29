"""Analyze SHAP feature importance across fitted outer folds."""

from .analysis import calculate_shap_stability
from .result import ShapStabilityResult
from .spec import ShapStabilitySpec

__all__ = ["ShapStabilityResult", "ShapStabilitySpec", "calculate_shap_stability"]
