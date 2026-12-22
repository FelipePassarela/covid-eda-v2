from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import confusion_matrix


@dataclass(frozen=True)
class ConfusionMatrix:
    """Binary counts with actual classes in rows and predictions in columns."""

    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int

    @classmethod
    def from_predictions(cls, y_true: ArrayLike, y_pred: ArrayLike) -> Self:
        counts = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = counts.ravel()
        return cls(int(tn), int(fp), int(fn), int(tp))

    def counts(self) -> dict[str, int]:
        return {
            "tn": self.true_negatives,
            "fp": self.false_positives,
            "fn": self.false_negatives,
            "tp": self.true_positives,
        }

    def as_array(self) -> NDArray[np.int64]:
        return np.array(
            [
                [self.true_negatives, self.false_positives],
                [self.false_negatives, self.true_positives],
            ],
            dtype=np.int64,
        )

    def normalized(self) -> NDArray[np.float64]:
        """Return proportions within each actual class, zero for absent classes."""
        counts = self.as_array()
        totals = counts.sum(axis=1, keepdims=True)
        proportions = np.zeros_like(counts, dtype=np.float64)
        return np.divide(counts, totals, out=proportions, where=totals != 0)
