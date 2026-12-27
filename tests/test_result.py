import mlx.core as mx
import numpy as np
import pytest

from maxwell_mlx.core import (
    GaussianPulse,
    LineDFTMonitor2D,
    PointProbe2D,
    PointSource2D,
    YeeGrid2D,
)
from maxwell_mlx.fdtd import FDTD2D
from maxwell_mlx.pngf.fdfd2d import FDFDGrid2D, solve_tmz_fdfd
from maxwell_mlx.simulation import RHS, Boundary, Grid, Simulation


@pytest.mark.parametrize(
    "pol,primary,shapes",
    [
        ("TMz", "Ez", {"Ez": (22, 18), "Hx": (22, 17), "Hy": (21, 18)}),
        ("TEz", "Hz", {"Hz": (21, 17), "Ex": (21, 18), "Ey": (22, 17)}),
    ],
)
def test_fdtd(pol, primary, shapes):
    device = mx.default_device()
    backend = "mlx-metal" if device == mx.gpu else "mlx-cpu"
    grid = YeeGrid2D(22, 18, 0.08, 0.11, npml_x=3, npml_y=3)
    src = PointSource2D(8, 7, GaussianPulse(1.0, 0.4, t0=0.1))
    p = PointProbe2D("probe", 8, 7)
    m = LineDFTMonitor2D("map", slice(7, 11), slice(5, 9), [0.2, 0.8])
    old = FDTD2D(grid, polarization=pol).run(21, [src], [p], [m], 1)
    r = Simulation(
        grid=Grid(22, 18, 0.08, 0.11),
        polarization=pol,
        backend=backend,
        boundary=Boundary("cpml", 3, 3),
        sources=[src],
        monitors=[p, m],
    ).run(n_steps=21, snapshot_every=1)
    assert mx.default_device() == device and r.metadata["backend"] == backend
    assert r.fields.keys() == shapes.keys()
    for k, v in r.fields.items():
        assert v.shape == shapes[k] and v.dtype == np.float32
        np.testing.assert_array_equal(v, old.final_fields[k])
        for axis, n, size, d in zip(r.coordinates[k], v.shape, (22, 18), (0.08, 0.11)):
            np.testing.assert_array_equal(
                axis, (np.arange(n) + (0.5 if n < size else 0)) * d
            )
        assert r.metadata["field_time_offsets"][k] == (
            0 if k == primary else (-0.5 if pol == "TMz" else 0.5)
        )
    assert r.frequency is None and r.performance["wall_time_s"] > 0
    np.testing.assert_array_equal(r.time, np.arange(21) * grid.dt)
    np.testing.assert_array_equal(r.snapshot_steps, old.snapshot_steps)
    np.testing.assert_array_equal(r.snapshots, old.snapshots)
    np.testing.assert_array_equal(r.monitors["probe"].values, old.probes["probe"])
    a = r.monitors["map"]
    assert a.component == primary and a.values.dtype == np.complex128
    np.testing.assert_array_equal(a.values, old.dft["map"])
    region = np.stack(r.snapshots)[:, 7:11, 5:9]
    direct = (
        np.einsum(
            "ft,txy->fxy", np.exp(-2j * np.pi * a.frequency[:, None] * r.time), region
        )
        * grid.dt
    )
    # A float32 accumulation over 21 steps plus phase rounding.
    assert np.linalg.norm(direct) > 0
    assert np.linalg.norm(a.values - direct) < 1e-5 * np.linalg.norm(direct)


@pytest.mark.parametrize("shape", [(12, 10), (120,), (120, 2)])
def test_frequency(shape):
    values = np.arange(np.prod(shape)).reshape(shape) * (1 + 2j)
    sim = Simulation(
        grid=Grid(12, 10, 0.08),
        solver="fdfd",
        boundary=Boundary("pml", 2, 2),
        sources=[RHS(values)],
    )
    grid = FDFDGrid2D(12, 10, 0.08, npml_x=2, npml_y=2)
    old = solve_tmz_fdfd(grid, 0.71, np.ones((12, 10)), values)
    values[:] = 0
    r = sim.run(frequency=0.71)
    assert r.time is None and not r.monitors and not r.snapshots
    assert list(r.fields) == ["Ez"] and r.fields["Ez"].dtype == np.complex128
    np.testing.assert_array_equal(r.frequency, [0.71])
    np.testing.assert_array_equal(r.fields["Ez"], old)
    with pytest.raises(ValueError, match="frequency"):
        sim.run(frequency=0)


def test_revision_recorded_once(monkeypatch, tmp_path):
    from maxwell_mlx import result

    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(result, "__file__", str(tmp_path / "src/maxwell_mlx/result.py"))
    calls = []

    def revision(*args, **kwargs):
        calls.append(args)
        return "abc123\n"

    monkeypatch.setattr(result.subprocess, "check_output", revision)
    result._revision.cache_clear()
    try:
        assert result._revision() == result._revision() == "abc123"
        assert len(calls) == 1
    finally:
        result._revision.cache_clear()
