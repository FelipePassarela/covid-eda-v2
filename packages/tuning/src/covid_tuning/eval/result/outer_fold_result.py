from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from imblearn.pipeline import Pipeline
from numpy.typing import NDArray


@dataclass(frozen=True)
class OuterFoldResult:
    """Fitted pipeline and positional indices for one outer fold.

    Repeat and fold numbers are one-based. Row indices are zero-based and
    refer to the input passed to cross-validation.
    """

    repeat: int
    fold: int
    pipeline: Pipeline
    train_indices: NDArray[np.intp]
    test_indices: NDArray[np.intp]


def collect_outer_folds(
    pipelines: Iterable[Pipeline],
    train_indices_per_fold: Iterable[NDArray[np.intp]],
    test_indices_per_fold: Iterable[NDArray[np.intp]],
    *,
    splits_per_repeat: int,
) -> tuple[OuterFoldResult, ...]:
    """Pair fitted pipelines with train and test indices in outer split order."""
    fold_data = zip(
        pipelines, train_indices_per_fold, test_indices_per_fold, strict=True
    )

    outer_folds = []
    for split_index, (pipeline, train_indices, test_indices) in enumerate(fold_data):
        repeat_index, fold_index = divmod(split_index, splits_per_repeat)
        outer_folds.append(
            OuterFoldResult(
                repeat=repeat_index + 1,
                fold=fold_index + 1,
                pipeline=pipeline,
                train_indices=train_indices,
                test_indices=test_indices,
            )
        )
    return tuple(outer_folds)
