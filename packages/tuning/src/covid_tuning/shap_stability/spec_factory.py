from omegaconf import DictConfig

from .spec import ShapStabilitySpec


def shap_stability_spec_from_config(config: DictConfig) -> ShapStabilitySpec | None:
    if not config.enabled:
        return None

    return ShapStabilitySpec(
        top_k=config.top_k,
        background_size=config.background_size,
        seed=config.seed,
    )
