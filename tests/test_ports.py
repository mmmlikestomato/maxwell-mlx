import numpy as np
import pytest

from maxwell_mlx.core import solve_tmz_slab_mode
from maxwell_mlx.pngf import FDFDGrid2D, solve_tmz_fdfd
from maxwell_mlx.ports import port, scattering


@pytest.mark.parametrize("eps2", [1.0, 2.25])
def test_step(eps2):
    dx = 0.02
    g = FDFDGrid2D(400, 35, dx, npml_x=50, npml_y=0)
    eps = np.ones((400, 35))
    eps[200:] = eps2
    rhs = np.zeros_like(eps)
    n, u = solve_tmz_slab_mode(eps[0], dx, 1)
    rhs[85] = u
    e = solve_tmz_fdfd(g, 1, eps, rhs)
    r, t = scattering(port(e, eps[0], 1, dx, 150, 7), port(e, eps[-1], 1, dx, 250, 7))
    assert abs(abs(r) ** 2 + abs(t) ** 2 - 1) < 1e-3
    # Transverse Dirichlet width spans 36 cell intervals.
    beta = np.sqrt(np.array([1.0, eps2]) - (1 / (2 * 36 * dx)) ** 2)
    assert abs(abs(r) - abs(beta[0] - beta[1]) / beta.sum()) < 0.01
    if eps2 == 1:
        assert abs(abs(t) ** 2 - 1) < 1e-3
        np.testing.assert_allclose(
            t, np.exp(-200j * np.arcsin(np.pi * dx * n)), atol=1e-3
        )
