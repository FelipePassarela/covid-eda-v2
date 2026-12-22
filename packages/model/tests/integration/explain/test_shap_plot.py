from io import BytesIO
from unittest.mock import patch

import pytest
from matplotlib import pyplot as plt
from shap import Explanation

from covid_model.explain.visualization import BeeswarmPlot


@pytest.mark.parametrize("max_display", [1, 2, 25])
def test_beeswarm_returns_a_renderable_figure_without_opening_a_window(
    explanation: Explanation, max_display: int, existing_figures: set[int]
) -> None:
    plot = BeeswarmPlot(max_display=max_display)
    figure = plot.draw(explanation)

    assert len(figure.axes[0].get_yticklabels()) == min(
        max_display, explanation.values.shape[1]
    )
    output = BytesIO()
    figure.savefig(output, format="png")
    assert output.getvalue().startswith(b"\x89PNG")
    assert set(plt.get_fignums()) == existing_figures


def test_drawing_failure_leaves_pyplot_untouched(
    explanation: Explanation, existing_figures: set[int]
) -> None:
    with (
        patch("shap.plots.beeswarm", side_effect=RuntimeError("drawing failed")),
        pytest.raises(RuntimeError, match="drawing failed"),
    ):
        BeeswarmPlot(max_display=2).draw(explanation)
    assert set(plt.get_fignums()) == existing_figures
