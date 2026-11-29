"""Shared SHAP explanations for fitted classifiers."""

from .calculator import (
    calculate_shap_importances,
    create_shap_explanation,
    extract_background_from,
)
from .model import model_for_shap

__all__ = [
    "calculate_shap_importances",
    "create_shap_explanation",
    "extract_background_from",
    "model_for_shap",
]
