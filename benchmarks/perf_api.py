"""Public Simulation end-to-end benchmarks including result construction."""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from perf import measure, problem

from maxwell_mlx.core import (
    GaussianPulse,
    LineDFTMonitor2D,
    PointProbe2D,
    PointSource2D,
)
from maxwell_mlx.simulation import Boundary, Grid, Material, Simulation


def run(out, case, engine):
    mx.set_default_device(mx.gpu)
    eps, _, point, dx, p, wave = problem("pml" if case == "mon" else case)
    f = 1 / 1.5 if case == "mzi" else 0.045
    src = PointSource2D(*point, GaussianPulse(f, f / np.pi, t0=4 / f))
    monitors = (
        ()
        if case != "mon"
        else (
            PointProbe2D("p", 60, 70),
            LineDFTMonitor2D("d", 61, slice(50, 90), [f, f * 1.1]),
        )
    )
    sim = Simulation(
        grid=Grid(*eps.shape, dx),
        background=Material(eps_r=eps),
        boundary=Boundary("cpml" if p else "pec", p, p),
        backend="mlx-metal",
        engine=engine,
        sources=(src,),
        monitors=monitors,
    )

    def forward():
        r = sim.run(n_steps=len(wave), snapshot_every=64 if monitors else None)
        arrays = list(r.fields.values())
        if monitors:
            arrays.extend(
                [
                    r.monitors["p"].values,
                    r.monitors["d"].values.real,
                    r.monitors["d"].values.imag,
                    *r.snapshots,
                ]
            )
        return arrays

    measure(
        forward, out, case + "-gpu-" + ("base" if engine == "standard" else engine), mx
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:])
