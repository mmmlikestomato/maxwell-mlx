"""Numerical, isolation and output ownership tests for prepared workspaces."""

import copy
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from maxwell_mlx.core import ContinuousWave, PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D, reuse


def setup(p=4, q=6, variable=False):
    grid = YeeGrid2D(45, 39, 0.1, 0.13, npml_x=p, npml_y=q)
    eps = np.random.default_rng(42).uniform(1.1, 2.4, (45, 39)) if variable else 1.4
    return FDTD2D(grid, eps_r=eps, mu_r=1.1, sigma_e=0.01), PointSource2D(
        17, 18, ContinuousWave(0.6)
    )


def supported(solver, src):
    if mx.default_device() != mx.gpu:
        with pytest.raises(ValueError, match="Metal"):
            solver.prepare_point(src, 128)
        return False
    if not Path(reuse.__file__).with_name("_dispatch.dylib").exists():
        with pytest.raises(RuntimeError, match="build_dispatch"):
            solver.prepare_point(src, 128)
        return False
    return True


@pytest.mark.parametrize(
    "p,q,n,depth,variable",
    [
        (0, 0, 103, 1, False),
        (1, 0, 98, 2, False),
        (0, 5, 105, 3, False),
        (6, 3, 384, 4, False),
        (4, 7, 128, 8, False),
        (5, 5, 204, 4, True),
        (5, 5, 204, 4, False),
    ],
)
def test_prepared(p, q, n, depth, variable):
    sim, src = setup(p, q, variable)
    if not supported(sim, src):
        return
    plan = sim.prepare_point(src, n, depth=depth)
    a = plan.run()
    original = {k: v.copy() for k, v in a.final_fields.items()}
    out = plan.allocate()
    for freq in (0.3, 0.6, 0.8):
        other = PointSource2D(src.ix, src.iy, ContinuousWave(freq))
        expected = sim.run(n, [other], engine="pipeline")
        result = plan.run(waveform=other.waveform, out=out)
        for k, v in expected.final_fields.items():
            assert result.final_fields[k] is out[k]
            np.testing.assert_array_equal(out[k], v)
            np.testing.assert_array_equal(a.final_fields[k], original[k])
        assert result.dispatch_stats["gpu_s"] >= 0
    np.testing.assert_array_equal(plan.run().final_fields["Ez"], original["Ez"])


def test_lease_and_errors():
    sim, src = setup()
    if not supported(sim, src):
        return
    with pytest.raises(ValueError, match="divide"):
        sim.prepare_point(src, 127, depth=4)
    for n in (0, -1):
        with pytest.raises(ValueError):
            sim.prepare_point(src, n)
    plan = sim.prepare_point(src, 128)
    with pytest.raises(TypeError):
        copy.copy(plan)
    out = plan.allocate()
    out["Hx"] = out["Ez"].ravel()[: out["Hx"].size].reshape(out["Hx"].shape)
    with pytest.raises(ValueError, match="overlap"):
        plan.run(out=out)
    with pytest.raises(ValueError, match="invalid out"):
        plan.run(out={**out, "Hy": out["Hy"].astype(float)})
    out = plan.allocate()
    out["Ez"].setflags(write=False)
    with pytest.raises(ValueError, match="invalid out"):
        plan.run(out=out)
    other = FDTD2D(sim.grid, eps_r=2.2)
    second = other.prepare_point(src, 128)
    for s, w in [(sim, plan), (other, second), (sim, plan)]:
        ref = s.run(128, [src], engine="resident")
        np.testing.assert_array_equal(
            w.run().final_fields["Ez"], ref.final_fields["Ez"]
        )
