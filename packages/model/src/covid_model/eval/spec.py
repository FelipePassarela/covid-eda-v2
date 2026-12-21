from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvaluationSpec:
    pipeline_path: Path
    data_path: Path
