from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from shap import Explanation

from covid_model.explain import ExplainingSpec, explain
from covid_model.explain.result import ExplainingResult
from covid_model.explain.tracking import ExplainingTracker


def test_explain_skips_drawing_when_result_tracking_fails() -> None:
    spec = ExplainingSpec(Path("model.pkl"), Path("data.csv"))
    result = MagicMock(spec=ExplainingResult)
    tracker = MagicMock(spec=ExplainingTracker)
    tracker.track_result.side_effect = RuntimeError("tracking failed")

    with (
        patch("covid_model.explain.explain._explain", return_value=result),
        patch("shap.plots.beeswarm") as draw,
        pytest.raises(RuntimeError, match="tracking failed"),
    ):
        explain(spec, tracker)

    tracker.track_spec.assert_called_once_with(spec)
    tracker.track_result.assert_called_once_with(result)
    draw.assert_not_called()
    tracker.track_beeswarm.assert_not_called()


def test_explain_records_importances_even_when_drawing_fails(
    explanation: Explanation,
) -> None:
    spec = ExplainingSpec(Path("model.pkl"), Path("data.csv"))
    result = MagicMock(spec=ExplainingResult, explanation=explanation)
    tracker = MagicMock(spec=ExplainingTracker)
    with (
        patch("covid_model.explain.explain._explain", return_value=result),
        patch(
            "covid_model.explain.explain.BeeswarmPlot.draw",
            side_effect=RuntimeError("drawing failed"),
        ),
        pytest.raises(RuntimeError, match="drawing failed"),
    ):
        explain(spec, tracker)

    tracker.track_result.assert_called_once_with(result)
    tracker.track_beeswarm.assert_not_called()
