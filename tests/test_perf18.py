"""Automatic engine selection and the CPML state transpose."""

import mlx.core as mx
import numpy as np
import pytest

from maxwell_mlx import io
from maxwell_mlx.core import ContinuousWave, PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D
from maxwell_mlx.fdtd.adjoint2d import _make_compiled_adjoint_vjp
from maxwell_mlx.fdtd.cpml_adjoint import metal_vjp
from maxwell_mlx.simulation import Boundary, Grid, Simulation


@pytest.mark.parametrize("p,q", [(0, 5), (1, 0), (6, 4)])
def test_cpml_transpose(p, q):
    x, y = 39, 32
    grid = YeeGrid2D(x, y, 0.1, 0.13, npml_x=p, npml_y=q)
    rng = np.random.default_rng(42)
    sim = FDTD2D(
        grid,
        eps_r=rng.uniform(1, 3, (x, y)),
        mu_r=rng.uniform(1, 2, (x, y)),
        sigma_e=0.01,
    )
    shapes = [
        (x, y),
        (x, y - 1),
        (x - 1, y),
        (x, y - 1),
        (x - 1, y),
        (x - 2, y - 2),
        (x - 2, y - 2),
    ]
    args = (
        sim._ca_ez,
        sim._cb_ez,
        sim._ch_x,
        sim._ch_y,
        sim.cpml,
        1 / grid.dx,
        1 / grid.dy,
        shapes,
    )
    if mx.default_device() != mx.gpu:
        with pytest.raises(ValueError, match="GPU"):
            metal_vjp(*args)
        return
    cotangents = [mx.array(rng.standard_normal(s).astype("f")) for s in shapes]
    reference = _make_compiled_adjoint_vjp(*args)(*cotangents)
    actual = metal_vjp(*args)(*cotangents)
    for a, b in zip(actual, reference, strict=True):
        np.testing.assert_allclose(np.array(a), np.array(b), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("steps,stride", [(7, None), (103, None), (103, 9)])
def test_auto_roundtrip(steps, stride, tmp_path):
    metal = mx.default_device() == mx.gpu
    kwargs = {
        "grid": Grid(41, 36, 0.1, 0.13),
        "backend": "mlx-metal" if metal else "mlx-cpu",
        "sources": (PointSource2D(19, 15, ContinuousWave(0.6)),),
        "boundary": Boundary("cpml", 6, 4),
    }
    run = {"n_steps": steps, "snapshot_every": stride}
    a = Simulation(**kwargs).run(**run)
    b = Simulation(**kwargs, engine="auto").run(**run)
    expected = (
        ("tiled" if stride else "pipeline") if metal and steps >= 32 else "standard"
    )
    assert b.config["resolved_engine"] == expected
    for k, v in a.fields.items():
        np.testing.assert_allclose(b.fields[k], v, rtol=1e-5, atol=1e-7)
    io.save(b, tmp_path / "run")
    repeat = io.rerun(io.load(tmp_path / "run"))
    np.testing.assert_array_equal(repeat.fields["Ez"], b.fields["Ez"])
