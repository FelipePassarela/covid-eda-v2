import pytest
from pydantic import ValidationError

from covid_tuning.shap_stability.spec import ShapStabilitySpec


@pytest.mark.parametrize("seed", [0, 2**32 - 1])
def test_shap_stability_spec_accepts_seed_at_either_limit(seed: int) -> None:
    assert ShapStabilitySpec(seed=seed).seed == seed


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_shap_stability_spec_rejects_seed_outside_sampling_range(seed: int) -> None:
    with pytest.raises(ValidationError, match="seed"):
        ShapStabilitySpec(seed=seed)
