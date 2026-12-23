"""Compare univariate filters on imputed genotype dosages."""

import pandas as pd
from sklearn.feature_selection import chi2, f_classif, mutual_info_classif


def score_loci(loci: pd.DataFrame, outcome: pd.Series) -> pd.DataFrame:
    """Use the same polymorphic loci for all three filters."""
    variable = loci.loc[:, loci.nunique() > 1]
    return pd.DataFrame(
        {
            "chi2": chi2(variable, outcome)[0],
            "F": f_classif(variable, outcome)[0],
            "MI": mutual_info_classif(variable, outcome, discrete_features=True),
        },
        index=variable.columns,
    )


def top_loci(scores: pd.Series, k: int) -> set[str]:
    """Match SelectKBest's stable ordering, including ties at the cutoff."""
    return set(scores.sort_values(kind="stable").tail(k).index)


def jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right)
