from pydantic import PositiveInt
from pydantic.dataclasses import dataclass

from covid_common.seed import RANDOM_STATE, RandomSeed


@dataclass(frozen=True)
class ShapStabilitySpec:
    """Configure each fold's ranking and SHAP reference sample."""

    seed: RandomSeed = RANDOM_STATE
    top_k: PositiveInt = 5
    background_size: PositiveInt = 100
