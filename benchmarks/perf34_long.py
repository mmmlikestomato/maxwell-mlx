"""Long propagation via asynchronous submit. Compare each endpoint to PERF31."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from perf import Wave
from perf28 import setup

from maxwell_mlx.core import PointSource2D


def run(root):
    sim, src, _ = setup("pml")
    rows = []
    for n in (4096, 65536, 1048576):
        k = np.arange(n)
        wave = (np.sin(2 * np.pi * (k % 32) / 32) * np.minimum(k / 256, 1)).astype("f")
        plan = sim.prepare_point(PointSource2D(src.ix, src.iy, Wave(wave)), n)
        ref = plan.run()
        with plan.stream(1) as stream:
            start = time.perf_counter()
            stream.submit()
            submit = time.perf_counter() - start
            ready = stream.ready()
            r = stream.receive()
        for key, v in r.final_fields.items():
            assert np.isfinite(v).all()
            np.testing.assert_array_equal(v, ref.final_fields[key])
        row = {
            "steps": n,
            "sync_s": ref.wall_time_s,
            "submit_s": submit,
            "ready_on_return": ready,
            "async_s": r.wall_time_s,
            "commands": r.dispatch_stats["commands"],
            "max_abs_ez": float(np.max(abs(r.final_fields["Ez"]))),
            "max_error": 0,
        }
        rows.append(row)
        print(row, flush=True)
    (root / "long.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
