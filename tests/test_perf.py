"""Differential checks against the unchanged stepper with actual source sampling."""

import mlx.core as mx
import numpy as np
import pytest

from maxwell_mlx.core import PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D
from maxwell_mlx.fdtd.fast import PointPlan, terminal_gradient


class Drive:
    def sample(self, times):
        return np.cos(3 * times) * np.exp(-(((times - 0.5) / 0.3) ** 2))


@pytest.mark.parametrize("pads", [(0, 0), (0, 4), (1, 1), (4, 6)])
def test_plan(pads):
    g = YeeGrid2D(38, 45, 0.1, 0.13, npml_x=pads[0], npml_y=pads[1])
    eps = np.ones((38, 45))
    eps[16:25] = 2.3
    sim = FDTD2D(g, eps_r=eps, sigma_e=0.01, mu_r=1.2)
    point = (17, 21)
    n = 99
    ref = sim.run(n, [PointSource2D(*point, Drive())]).final_fields
    wave = mx.array(Drive().sample((np.arange(n) + 0.5) * g.dt), dtype=mx.float32)[
        :, None
    ] * float(-sim._cb_ez_full[point])
    engines = ["mlx", "metal"] if mx.default_device() == mx.gpu else ["mlx"]
    for engine in engines:
        data = wave if engine == "mlx" else mx.concatenate([wave, -wave], axis=1)
        plan = PointPlan(sim, point, engine=engine)
        for out, name in zip(plan(data), ("Ez", "Hx", "Hy"), strict=True):
            np.testing.assert_allclose(
                np.array(out[0]), ref[name], atol=1e-7, rtol=1e-5
            )
            if engine == "metal":
                np.testing.assert_allclose(
                    np.array(out[1]), -ref[name], atol=1e-7, rtol=1e-5
                )


def test_checkpoint_gradient():
    eps = mx.full((31, 27), 1.5)
    w = mx.sin(0.2 * mx.arange(83))
    a, b = [terminal_gradient(eps, w, (12, 10), 0.65, 1.0, span=k) for k in (0, 12)]
    for v, r in zip(a, b, strict=True):
        np.testing.assert_allclose(np.array(v), np.array(r), atol=2e-6, rtol=1e-4)


def test_plan_invalid():
    sim = FDTD2D(YeeGrid2D(32, 32, 1))
    with pytest.raises(ValueError):
        PointPlan(sim, (-2, 3))
    with pytest.raises(ValueError):
        PointPlan(sim, (3, 3))(mx.ones((5, 2)))
