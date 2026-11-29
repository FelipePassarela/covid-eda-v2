from typing import Annotated

from pydantic import Field, PositiveInt
from pydantic.dataclasses import dataclass

from covid_common.constants import RANDOM_STATE


@dataclass(frozen=True)
class ShapStabilitySpec:
    """Configure each fold's ranking and SHAP reference sample."""

    seed: Annotated[int, Field(ge=0, lt=2**32)] = RANDOM_STATE
    top_k: PositiveInt = 5
    background_size: PositiveInt = 100
