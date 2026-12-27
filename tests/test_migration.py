"""Ensure both examples and the legacy engines agree after input conversion."""

import runpy
from pathlib import Path

import numpy as np

from maxwell_mlx._examples import time_domain
from maxwell_mlx.core import GaussianPulse, PointProbe2D, PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D
from maxwell_mlx.pngf.fdfd2d import FDFDGrid2D, solve_tmz_fdfd


def test_metres_and_source_timing():
    g = YeeGrid2D(25, 20, 0.02, 0.03, 0.85, 3, 2)
    src = [PointSource2D(6, 6, GaussianPulse(2.0, 1.0, t0=0.1))]
    probes = [PointProbe2D("rx", 8, 8)]
    eps = np.ones((25, 20))
    sigma = eps.copy()
    sigma[12:] = 50
    raw = FDTD2D(g, eps_r=eps, sigma_e=sigma).run(25, src, probes)
    r = time_domain(g, eps, src, sigma=sigma, monitors=probes, length_unit_m=1.0).run(
        n_steps=25
    )
    assert r.metadata["length_unit_m"] == 1 and r.config["dt"] == g.dt
    np.testing.assert_array_equal(
        raw.probes["rx"], r.monitors["rx"].values, strict=True
    )


def test_splitter_full_reference():
    forward = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/02_splitter_pngf_robust.py")
    )["forward_field"]
    g = FDFDGrid2D(16, 17, 0.04, 0.05, 3, 2)
    eps = np.ones((16, 17))
    eps[:, 7:10] = 8
    src = np.zeros_like(eps, dtype=complex)
    src[5, 7:10] = 1j
    np.testing.assert_array_equal(
        forward(g, 0.65, eps, src), solve_tmz_fdfd(g, 0.65, eps, src), strict=True
    )
