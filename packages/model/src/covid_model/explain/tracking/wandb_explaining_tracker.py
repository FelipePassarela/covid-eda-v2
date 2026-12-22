from typing import Self

import wandb
from matplotlib.figure import Figure

from covid_model.explain.result import ExplainingResult
from covid_model.explain.spec import ExplainingSpec


class WandBExplainingTracker:
    def __init__(self, run_name: str) -> None:
        self._run_name = run_name

    def __enter__(self) -> Self:
        self._run = wandb.init(
            project="covid",
            name=self._run_name,
            job_type="explaining",
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._run.finish()

    def track_spec(self, spec: ExplainingSpec) -> None:
        self._run.config.update(
            {
                "pipeline/path": str(spec.pipeline_path),
                "pipeline/name": spec.pipeline_path.stem,
                "data/path": str(spec.data_path),
                "shap/max_display": spec.max_display,
            }
        )

    def track_result(self, result: ExplainingResult) -> None:
        self._run.config.update({"pipeline/steps": str(result.pipeline.steps)})
        self._run.summary.update(
            {
                "data/background/n_samples": len(result.X_background),
                "data/background/n_features": result.X_background.shape[1],
                "data/foreground/n_samples": len(result.X_foreground),
                "data/foreground/n_features": result.X_foreground.shape[1],
            }
        )
        self._run.log({"shap/importances": wandb.Table(data=result.importances)})

    def track_beeswarm(self, figure: Figure) -> None:
        self._run.log({"shap/beeswarm": wandb.Image(figure)})
