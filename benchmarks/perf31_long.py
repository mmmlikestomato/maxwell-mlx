"""Long continuous CPML drive: same phase at each stop, fresh initial condition."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from perf import Wave
from perf28 import setup

from maxwell_mlx.core import PointSource2D


def run(out):
    sim, src, _ = setup("pml")
    rows = []
    for n in (4096, 65536, 1048576):
        k = np.arange(n)
        wave = (np.sin(2 * np.pi * (k % 32) / 32) * np.minimum(k / 256, 1)).astype("f")
        point = PointSource2D(src.ix, src.iy, Wave(wave))
        plan = sim.prepare_point(point, n)
        t = time.perf_counter()
        a = sim.run(n, [point], engine="resident")
        b = plan.run()
        seconds = time.perf_counter() - t
        for key, v in b.final_fields.items():
            assert np.isfinite(v).all()
            np.testing.assert_array_equal(a.final_fields[key], v)
        field = b.final_fields["Ez"].astype(float)
        if not rows:
            ref = field
        drift = np.linalg.norm(field - ref) / np.linalg.norm(ref)
        rows.append(
            {
                "steps": n,
                "max_abs_ez": float(np.abs(field).max()),
                "relative_to_4096": float(drift),
                "both_wall_s": seconds,
                "commands": b.dispatch_stats["commands"],
            }
        )
        print(rows[-1], flush=True)
    (out / "long.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
