"""Public integration and device checks for the experimental tiled backend."""

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from maxwell_mlx import io
from maxwell_mlx.core import (
    ContinuousWave,
    LineDFTMonitor2D,
    LineSource2D,
    PointProbe2D,
    PointSource2D,
    UnidirectionalModeSource2D,
    YeeGrid2D,
)
from maxwell_mlx.fdtd import FDTD2D
from maxwell_mlx.fdtd.fast import terminal_gradient
from maxwell_mlx.fdtd.metal_adjoint import metal_terminal_gradient
from maxwell_mlx.fdtd.tiled import TilePlan
from maxwell_mlx.simulation import Boundary, Grid, Material, Simulation


def test_engine_contract():
    for kwargs in (
        {"backend": "mlx-cpu"},
        {"compiled": False},
        {"polarization": "TEz"},
        {"engine": "unknown"},
    ):
        options = {"backend": "mlx-metal", "engine": "tiled", **kwargs}
        with pytest.raises(ValueError, match="engine"):
            Simulation(grid=Grid(40, 40, 0.1), **options)


@pytest.mark.parametrize("observed", [False, True, "multi"])
def test_public_metal(observed, tmp_path):
    wave = ContinuousWave(0.6)
    sources = (PointSource2D(19, 15, wave),)
    monitors = ()
    if observed == "multi":
        sources += (
            LineSource2D(8, slice(10, 19), wave),
            UnidirectionalModeSource2D(
                12, slice(8, 21), wave, np.linspace(0.1, 1, 13), 1.2
            ),
        )
    if observed:
        monitors = (
            PointProbe2D("p", 22, 13),
            PointProbe2D("q", 21, 14),
            LineDFTMonitor2D("pixel", 15, 5, [0.4]),
            LineDFTMonitor2D("f", 15, slice(5, 24), [0.4, 0.6]),
        )
    s = Simulation(
        grid=Grid(41, 36, 0.1, 0.13),
        backend="mlx-metal",
        sources=sources,
        monitors=monitors,
        boundary=Boundary("cpml", 6, 4),
    )
    if mx.default_device() != mx.gpu:
        assert replace(s, engine="tiled").engine == "tiled"
        return
    for eps in [1.1, 2.4]:
        setup = replace(s, background=Material(eps_r=eps, mu_r=1.2, sigma_e=0.01))
        args = {"n_steps": 103, "snapshot_every": 7 if observed else None}
        a = setup.run(**args)
        b = replace(setup, engine="tiled").run(**args)
        for k, v in a.fields.items():
            np.testing.assert_allclose(b.fields[k], v, atol=1e-7, rtol=1e-5)
        for k, v in a.monitors.items():
            np.testing.assert_allclose(
                b.monitors[k].values, v.values, atol=1e-7, rtol=1e-5
            )
        np.testing.assert_allclose(b.snapshots, a.snapshots, atol=1e-7, rtol=1e-5)
        np.testing.assert_array_equal(b.snapshot_steps, a.snapshot_steps)
    io.save(b, tmp_path / "roundtrip")
    loaded = io.load(tmp_path / "roundtrip")
    assert loaded.config["engine"] == "tiled"
    repeat = io.rerun(loaded)
    np.testing.assert_array_equal(repeat.fields["Ez"], b.fields["Ez"])


@pytest.mark.parametrize("p,q", [(0, 0), (1, 0), (3, 7)])
def test_tile_halo_and_batch(p, q):
    solver = FDTD2D(YeeGrid2D(51, 47, 0.1, 0.08, npml_x=p, npml_y=q))
    if mx.default_device() != mx.gpu:
        with pytest.raises(ValueError, match="GPU"):
            TilePlan(solver, (24, 24))
        return
    point = (24, 24)
    wave = ContinuousWave(0.7)
    n = 75
    ref = solver.run(n, [PointSource2D(*point, wave)]).final_fields
    u = mx.array(
        wave.sample((np.arange(n) + 0.5) * solver.grid.dt), dtype=mx.float32
    ) * (-solver.grid.dt)
    drives = mx.stack([u, -u, u * 0], axis=1)
    for depth in (3, 4):
        fields = TilePlan(solver, point, depth=depth)(drives)
        for result, name in zip(fields, ("Ez", "Hx", "Hy"), strict=True):
            np.testing.assert_allclose(
                np.array(result),
                np.stack([ref[name], -ref[name], ref[name] * 0]),
                rtol=1e-5,
                atol=1e-7,
            )


def test_native_gradient():
    eps = mx.array(np.random.default_rng(42).uniform(1, 2, (35, 23)), dtype=mx.float32)
    wave = mx.sin(0.24 * mx.arange(101))
    args = (eps, wave, (12, 10), 0.063, 0.1)
    if mx.default_device() != mx.gpu:
        with pytest.raises(ValueError, match="Metal"):
            metal_terminal_gradient(*args)
        return
    expected = terminal_gradient(*args, span=0)
    actual = metal_terminal_gradient(*args, span=12)
    for a, b in zip(actual, expected, strict=True):
        assert np.linalg.norm(np.array(a - b)) / np.linalg.norm(np.array(b)) < 1e-4
