import numpy as np
import pytest
from hydra import compose, initialize_config_module
from hydra.utils import instantiate


@pytest.mark.parametrize(
    ("preprocessor", "step", "k"),
    [
        ("linear", "selector", 10),
        ("tree-selectk", "selector", 50),
        ("tree-selectk-mrmr", "filter", 250),
    ],
)
def test_selectk_scores_discrete_genotypes_by_mutual_information(preprocessor, step, k):
    with initialize_config_module(config_module="covid_common.conf", version_base=None):
        config = compose(config_name=f"pipeline/preprocessor/{preprocessor}")
    selector = instantiate(config.pipeline.preprocessor.steps[step])

    # Only heterozygotes are cases. Both groups have the same mean dosage.
    dosage = np.tile([0, 1, 1, 2], 5)
    outcome = (dosage == 1).astype(int)
    genotypes = np.column_stack([dosage, 2 - dosage])

    assert selector.k == k
    selector.set_params(k=1).fit(genotypes, outcome)
    np.testing.assert_allclose(selector.scores_, [np.log(2), np.log(2)])
