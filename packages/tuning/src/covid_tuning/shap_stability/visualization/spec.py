from pydantic import PositiveInt
from pydantic.dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class ShapPlotSpec:
    """Display settings and outer validation context shared by SHAP plots."""

    top_k: PositiveInt
    n_folds: PositiveInt
    max_display: PositiveInt = 20
