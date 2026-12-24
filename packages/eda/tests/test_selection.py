import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2

from covid_eda.selection import jaccard, score_loci, top_loci


def test_flipping_alleles_reproduces_the_report_example():
    dosages = np.repeat([0, 1, 2, 0, 1, 2], [64, 32, 4, 81, 18, 1])
    loci = pd.DataFrame({"G": dosages, "A": 2 - dosages})
    outcome = pd.Series(np.repeat([1, 0], 100))

    scores = score_loci(loci, outcome)

    np.testing.assert_allclose(scores["chi2"], [20 / 3, 20 / 17])
    np.testing.assert_allclose(scores["F"], [7.92, 7.92])
    np.testing.assert_allclose(scores["MI"].to_numpy(), scores["MI"].iloc[0])


def test_selection_matches_selectkbest_at_a_tie_and_excludes_constant_loci():
    loci = pd.DataFrame({"a": [0, 1, 0, 1], "b": [0, 1, 0, 1], "c": [2] * 4})
    outcome = pd.Series([0, 0, 0, 1])
    expected = SelectKBest(chi2, k=1).fit(loci, outcome).get_feature_names_out()

    scores = score_loci(loci, outcome)

    assert list(scores.index) == ["a", "b"]
    assert top_loci(scores["chi2"], 1) == set(expected)


def test_jaccard_counts_shared_loci_once():
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
