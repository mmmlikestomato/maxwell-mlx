import mlx.core as mx
import numpy as np
import pytest

from maxwell_mlx.core import (
    ContinuousWave,
    LineDFTMonitor2D,
    LineSource2D,
    PointProbe2D,
    PointSource2D,
)
from maxwell_mlx.simulation import RHS, Boundary, Grid, Material, Region, Simulation

G = Grid(32, 28, 0.1)
P = PointProbe2D("p", 5, 5)
W = ContinuousWave(1.0)


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"courant": 1.1}, "courant"),
        ({"background": Material(0.5)}, "CFL"),
        ({"background": Material(np.nan)}, "eps_r"),
        ({"background": Material(sigma_e=-1)}, "sigma_e"),
        ({"boundary": Boundary("pec", 2, 2)}, "pec"),
        ({"backend": "scipy-cpu"}, "backend"),
        ({"precision": "float64"}, "precision"),
        ({"monitors": (P, P)}, "unique"),
        ({"monitors": (PointProbe2D("a", 31, 0),), "polarization": "TEz"}, "index"),
        ({"monitors": (LineDFTMonitor2D("f", 1, slice(None), [99]),)}, "Nyquist"),
        ({"sources": (PointSource2D(0, 1, W),)}, "interior"),
        ({"sources": (LineSource2D(2, slice(4, 4), W),)}, "empty"),
        ({"sources": (LineSource2D(2, slice(4, 7), W, np.ones(2)),)}, "profile"),
        ({"solver": "fdfd", "polarization": "TEz"}, "polarization"),
        ({"solver": "fdfd", "monitors": (P,)}, "monitors"),
        ({"solver": "fdfd", "sources": (RHS(np.ones(3)),)}, "RHS"),
        ({"solver": "fdfd", "compiled": False}, "compiled"),
        ({"solver": "fdfd", "backend": "mlx-metal"}, "backend"),
    ],
)
def test_invalid(kwargs, reason):
    with pytest.raises(ValueError, match=reason):
        Simulation(grid=G, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_steps": 0},
        {"n_steps": True},
        {"n_steps": 5, "snapshot_every": 0},
        {"frequency": 1.0},
    ],
)
def test_bad_run(kwargs):
    with pytest.raises(ValueError):
        Simulation(grid=G).run(**kwargs)


def test_geometry_and_device():
    mask = np.zeros((32, 28), bool)
    mask[8:10] = True
    eps = np.ones(mask.shape)
    sim = Simulation(
        grid=G,
        background=Material(eps),
        geometry=[Region(mask, Material(2)), Region(mask, Material(3))],
        boundary=Boundary("pec", 0, 0),
        sources=[LineSource2D(4, slice(2, 6), W)],
    )
    mask[:] = False
    eps[:] = 4
    previous = mx.default_device()
    r = sim.run(n_steps=5)
    assert previous == mx.default_device()
    assert r.metadata["backend"] == "mlx-cpu"
    assert r.materials["eps_r"][8, 1] == 3 and r.materials["eps_r"][7, 1] == 1
    assert not r.snapshots and r.snapshot_steps.size == 0
    with pytest.raises(ValueError):
        r.fields["Ez"][0, 0] = 1
    with pytest.raises(TypeError):
        r.config["grid"]["dx"] = 1


def test_metal_unavailable(monkeypatch):
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Metal"):
        Simulation(grid=G, backend="mlx-metal").run(n_steps=2)
