import numpy as np
import pytest

from maxwell_mlx.robust import exchange, refine_peaks


def test_peak():
    f = np.linspace(0, 1, 11)

    def curve(i, z):
        return -((z - 0.427) ** 2)

    v, i, z = refine_peaks(curve(0, f)[None], f, 1, curve)
    assert abs(z - 0.427) < 0.0001
    assert i == 0 and v <= 0


def test_exchange():
    x, h = exchange([0], lambda a: (a, [[1]]), lambda a, p: a + 1)
    assert x[0] == 0 and len(h) == 2
    with pytest.raises(ValueError):
        exchange([0], lambda a: ([np.nan], [[1]]), None)
