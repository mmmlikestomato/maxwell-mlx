"""Integration checks for the optional Metal queue."""

from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from maxwell_mlx import io
from maxwell_mlx.core import ContinuousWave, PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D, reuse
from maxwell_mlx.simulation import Boundary, Grid, Simulation


@pytest.mark.parametrize(
    "p,q,n", [(0, 0, 384), (0, 5, 103), (1, 0, 66), (6, 4, 207), (7, 5, 1024)]
)
def test_two_buffers(p, q, n):
    grid = YeeGrid2D(43, 39, 0.1, 0.13, npml_x=p, npml_y=q)
    src = [PointSource2D(16, 18, ContinuousWave(0.6))]
    rng = np.random.default_rng(42)
    for _ in range(2):
        sim = FDTD2D(grid, eps_r=rng.uniform(1, 3, (43, 39)), mu_r=1.1, sigma_e=0.01)
        if mx.default_device() != mx.gpu:
            with pytest.raises(ValueError, match="engine"):
                sim.run(n, src, engine="reuse")
            return
        with pytest.raises(ValueError, match="final fields"):
            sim.run(n, src, snapshot_every=8, engine="reuse")
        if not Path(reuse.__file__).with_name("_dispatch.dylib").exists():
            with pytest.raises(RuntimeError, match="build_dispatch"):
                sim.run(n, src, engine="reuse")
            return
        reference = sim.run(n, src, engine="pipeline")
        result = sim.run(n, src, engine="reuse")
        for key, v in result.final_fields.items():
            np.testing.assert_array_equal(v, reference.final_fields[key])
        assert result.dispatch_stats["buffer_bytes"] > 0
        assert (
            1
            <= result.dispatch_stats["min_blocks"]
            <= result.dispatch_stats["max_blocks"]
            <= 128
        )
        if n == 1024:
            assert result.dispatch_stats["commands"] >= 3


def test_reuse_roundtrip(tmp_path):
    sim = Simulation(
        grid=Grid(45, 37, 0.1),
        backend="mlx-metal",
        engine="reuse",
        boundary=Boundary("cpml", 6, 4),
        sources=(PointSource2D(20, 16, ContinuousWave(0.6)),),
    )
    with pytest.raises(ValueError, match="engine"):
        replace(sim, backend="mlx-cpu")
    if (
        mx.default_device() != mx.gpu
        or not Path(reuse.__file__).with_name("_dispatch.dylib").exists()
    ):
        return
    a = sim.run(n_steps=256)
    assert a.performance["dispatch"]["commands"] >= 2
    io.save(a, tmp_path / "reuse")
    b = io.rerun(io.load(tmp_path / "reuse"))
    np.testing.assert_array_equal(a.fields["Ez"], b.fields["Ez"])
