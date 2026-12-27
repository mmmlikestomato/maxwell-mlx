"""Recompute legacy and unified forward data on the same selected device."""

import argparse
import json
import runpy
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from maxwell_mlx import io
from maxwell_mlx.core import LineDFTMonitor2D, PointProbe2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D
from maxwell_mlx.simulation import Simulation

ROOT = Path(__file__).resolve().parents[1]
RUN = Simulation.run


def example(number):
    return runpy.run_path(str(next((ROOT / "examples").glob(f"{number:02}_*.py"))))


def compare(out, case, sim, **kwargs):
    r = RUN(sim, **kwargs)
    g, b = sim.grid, sim.boundary
    grid = YeeGrid2D(g.nx, g.ny, g.dx, g.dy, sim.courant, b.npml_x, b.npml_y)
    old = FDTD2D(grid, eps_r=sim.background.eps_r, sigma_e=sim.background.sigma_e).run(
        kwargs["n_steps"],
        list(sim.sources),
        [m for m in sim.monitors if isinstance(m, PointProbe2D)],
        [m for m in sim.monitors if isinstance(m, LineDFTMonitor2D)],
        kwargs.get("snapshot_every"),
    )
    for name, v in old.final_fields.items():
        np.testing.assert_array_equal(v, r.fields[name], strict=True)
    for name, v in (old.probes | old.dft).items():
        np.testing.assert_array_equal(v, r.monitors[name].values, strict=True)
    np.testing.assert_array_equal(old.snapshot_steps, r.snapshot_steps)
    for a, c in zip(old.snapshots, r.snapshots, strict=True):
        np.testing.assert_array_equal(a, c, strict=True)
    metrics = {
        "max_abs": 0,
        "relative_l2": 0,
        "atol": 0,
        "rtol": 0,
        "peak_Ez": float(abs(r.fields["Ez"]).max()),
    }
    io.save(r, out / case, metrics=metrics, summary=True)
    return r


def first(out):
    wave = example(0)["propagation"]
    radar = example(5)
    for case in ("vacuum", "cylinder", "air", "plate"):
        with patch.object(
            Simulation,
            "run",
            lambda sim, case=case, **kw: compare(out, case, sim, **kw),
        ):
            if case in ("vacuum", "cylinder"):
                wave(vacuum=case == "vacuum")
            else:
                t, signal, _ = radar["simulate"]("mlx", shape=case)
                if case == "air":
                    air = signal
    echo = signal - air
    _, peaks = radar["measure"](t, echo)
    ranges = t[peaks] / 2
    np.testing.assert_allclose(ranges, [4.0], atol=0.05, rtol=0)
    ref = (
        radar["simulate"]("numpy", stride=None)[1]
        - radar["simulate"]("numpy", stride=None, shape="air")[1]
    )
    err = float(np.linalg.norm(echo - ref) / np.linalg.norm(ref))
    if not err < 1e-3:
        raise ValueError(err)
    report = {
        "range_m": ranges.tolist(),
        "target_m": 4,
        "atol_m": 0.05,
        "numpy_relative_l2": err,
        "limit": 1e-3,
    }
    (out / "radar.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    opts.out.mkdir(parents=True)
    mx.set_default_device(mx.gpu if mx.metal.is_available() else mx.cpu)
    first(opts.out)
