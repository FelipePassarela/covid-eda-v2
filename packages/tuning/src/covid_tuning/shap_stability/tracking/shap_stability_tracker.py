from typing import Protocol

from ..result import ShapStabilityResult
from ..visualization import ShapStabilityFigures


class ShapStabilityTracker(Protocol):
    """Record numerical results independently of figure rendering."""

    def track_result(self, result: ShapStabilityResult) -> None: ...

    def track_figures(self, figures: ShapStabilityFigures) -> None: ...
