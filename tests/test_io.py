import json
import subprocess
import sys

import numpy as np
import pytest

from maxwell_mlx import io
from maxwell_mlx.core import (
    GaussianPulse,
    LineDFTMonitor2D,
    PointProbe2D,
    PointSource2D,
)
from maxwell_mlx.simulation import RHS, Boundary, Grid, Simulation


@pytest.mark.parametrize("td", [True, False])
def test_roundtrip(td, tmp_path):
    g = Grid(16, 15, 0.05)
    if td:
        r = Simulation(
            grid=g,
            boundary=Boundary("pec", 0, 0),
            sources=[PointSource2D(5, 5, GaussianPulse(1, 0.5, t0=0.2))],
            monitors=[
                PointProbe2D("a", 5, 5),
                LineDFTMonitor2D("d", 5, slice(2, 7), [1, 2]),
            ],
        ).run(n_steps=10, snapshot_every=3)
    else:
        r = Simulation(
            grid=g,
            solver="fdfd",
            boundary=Boundary("pml", 2, 2),
            sources=[RHS(np.ones((240, 2)) * 1j)],
        ).run(frequency=0.7)
    path = io.save(r, tmp_path / "run", report=True, metrics={"test": 1})
    with pytest.raises(FileExistsError):
        io.save(r, path)
    if td:
        from dataclasses import replace

        with pytest.raises(ValueError, match="snapshot steps"):
            io.save(
                replace(
                    r, snapshots=r.snapshots[1:], snapshot_steps=r.snapshot_steps[1:]
                ),
                tmp_path / "bad",
            )
    loaded = io.load(path)
    assert loaded.metadata == r.metadata and loaded.performance == r.performance
    assert loaded.config["grid"] == r.config["grid"]
    for other in (loaded, io.rerun(loaded)):
        for k, v in r.fields.items():
            np.testing.assert_array_equal(other.fields[k], v, strict=True)
            for x, y in zip(r.coordinates[k], other.coordinates[k]):
                np.testing.assert_array_equal(x, y)
        for k, m in r.monitors.items():
            np.testing.assert_array_equal(
                other.monitors[k].values, m.values, strict=True
            )
        np.testing.assert_array_equal(other.snapshot_steps, r.snapshot_steps)
        np.testing.assert_array_equal(other.snapshots, r.snapshots)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """import sys,matplotlib
matplotlib.use('Agg')
from maxwell_mlx import io,plotting
r=io.load(sys.argv[1])
plotting.summary(r).savefig(sys.argv[1]+'/replay.png')
assert 'maxwell_mlx.fdtd.solver2d' not in sys.modules
""",
            str(path),
        ],
        check=True,
    )
    assert (path / "replay.png").stat().st_size > 100
    config = path / "config.json"
    config.write_text(
        json.dumps({**json.loads(config.read_text()), "format_version": "2.0"})
    )
    with pytest.raises(ValueError, match="version"):
        io.load(path)
