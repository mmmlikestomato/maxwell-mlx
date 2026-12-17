"""Cross-check the streaming two-frequency plane used in the apartment example."""
import numpy as np

from maxwell_mlx.core import GaussianPulse, LineDFTMonitor2D, PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D


def test_strided_dual_frequency_plane_agrees_with_saved_fields():
    grid = YeeGrid2D(52, 48, dx=0.005, npml_x=8, npml_y=8)
    x, y = slice(11, 42, 4), slice(9, 39, 3)
    eps = np.ones((grid.nx, grid.ny))
    eps[28:31, 12:38] = 2.25
    freqs = np.array([2.4e9, 5e9]) / 299792458.0
    source = PointSource2D(17, 25, GaussianPulse(f0=12.3, fwidth=10))
    plane = LineDFTMonitor2D("plane", x, y, freqs)
    result = FDTD2D(grid, eps_r=eps, sigma_e=(eps > 1) * 16.0).run(
        160, sources=[source], dft_monitors=[plane], snapshot_every=1
    )
    samples = np.stack(result.snapshots)[:, x, y]
    t = np.arange(result.n_steps) * result.dt
    weights = np.exp(-2j * np.pi * freqs[:, None] * t) * result.dt
    direct = np.einsum("ft,txy->fxy", weights, samples)
    assert direct.shape == result.dft["plane"].shape == (2, 8, 10)
    for saved, online in zip(direct, result.dft["plane"]):
        assert np.linalg.norm(saved) > 0
        assert np.linalg.norm(saved - online) / np.linalg.norm(saved) < 1e-5
