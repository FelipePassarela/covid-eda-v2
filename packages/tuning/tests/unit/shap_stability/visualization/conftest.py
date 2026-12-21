from collections.abc import Iterator

import pytest
from matplotlib import pyplot as plt
from matplotlib.figure import Figure


@pytest.fixture
def figure() -> Iterator[Figure]:
    figure = plt.figure()
    try:
        yield figure
    finally:
        plt.close(figure)
