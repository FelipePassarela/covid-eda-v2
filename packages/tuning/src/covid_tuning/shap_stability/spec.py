from pydantic import PositiveInt
from pydantic.dataclasses import dataclass

from covid_common.constants import RANDOM_STATE
from covid_tuning.common.seed import RandomSeed


@dataclass(frozen=True)
class ShapStabilitySpec:
    """Configure each fold's ranking and SHAP reference sample."""

    seed: RandomSeed = RANDOM_STATE
    top_k: PositiveInt = 5
    background_size: PositiveInt = 100
