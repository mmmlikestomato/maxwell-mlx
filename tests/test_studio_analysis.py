import numpy as np
import pytest

from maxwell_mlx.studio.diagnostics import Monitor, fft, ratios, reason, sites
from maxwell_mlx.studio.model import project, validate


def test_fft():
    for n in [99, 100]:
        f, a = fft(3 * np.cos(np.arange(n) * 2 * np.pi * 7 / n), 0.1)
        assert f[a.argmax()] == pytest.approx(70000 / n)
        assert a.max() == pytest.approx(3)


def test_flux():
    d = project()
    ref = np.array([[[1], [1]], [[-1], [-1]]], complex)
    field = np.array([[[1 + 0.3j], [0.8]], [[-1 + 0.3j], [-0.8]]], complex)
    assert ratios(d, field, ref)[-2:] == pytest.approx([0.09, 0.64])
    assert ratios(d, ref, ref)[-2:] == pytest.approx([0, 1])
    with pytest.raises(ValueError):
        ratios(d, field, ref * 0)


def test_sites():
    d = project()
    assert not reason(d)
    assert reason(d | {"pulse": 1})
    with pytest.raises(ValueError):
        validate(d | {"monitors": [1, 1, 1, 1]})
    m = Monitor(d)
    x, y, a, _b = sites(d)
    field = np.zeros((d["nx"], d["ny"]))
    field[x, y] = 2
    field[a, :] = 1
    assert m.sample(1, field) == (2, 0, 0)
    assert m.sample(2, field)[1] > 0
