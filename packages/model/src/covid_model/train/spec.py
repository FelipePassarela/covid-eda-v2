from dataclasses import dataclass
from pathlib import Path

from imblearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold


@dataclass(frozen=True)
class ThresholdTuningSpec:
    scoring: str
    cv: RepeatedStratifiedKFold
    n_jobs: int


@dataclass(frozen=True)
class TrainingSpec:
    model: Pipeline
    data_path: Path
    model_output_path: Path
    threshold_tuning: ThresholdTuningSpec | None = None
