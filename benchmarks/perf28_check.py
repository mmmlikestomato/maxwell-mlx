"""Paired CPML measurements under deterministic counts of CPU workers."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from perf28 import pressure, setup

from maxwell_mlx.policy import measured_engine


def paired(out, load):
    sim, src, n = setup("pml")
    choice = measured_engine(sim.grid, n, src, 75)
    samples = np.empty((5, 200, 2))
    options = [{"engine": "stream"}, {"engine": "auto", "memory_budget_mib": 75}]
    with pressure(load):
        for block in range(5):
            for i in range(-4, 200):
                results = []
                for j in (0, 1) if (block + i) % 2 else (1, 0):
                    t = time.perf_counter()
                    r = sim.run(n, [src], **options[j])
                    ms = 1000 * (time.perf_counter() - t)
                    if i >= 0:
                        samples[block, i, j] = ms
                    results.append(r.final_fields)
                    del r
                for k, v in results[0].items():
                    np.testing.assert_array_equal(v, results[1][k])
                del results
    a, b, c = np.percentile(samples, [50, 90, 99], axis=1)
    win = int(np.sum(c[:, 1] < c[:, 0]))
    stable = int(np.sum((b[:, 1] < b[:, 0]) & ((b / a)[:, 1] < (b / a)[:, 0])))
    pct = np.percentile(samples, [50, 90, 99, 100], axis=(0, 1))
    data = {
        "workers": load,
        "engine": choice,
        "p99_wins": win,
        "stable": stable,
        "percentiles": pct.tolist(),
        "ms": samples.tolist(),
    }
    (out / f"load-{load}.json").write_text(json.dumps(data, allow_nan=False))
    print(load, win, stable, np.round(pct, 3).tolist(), flush=True)


if __name__ == "__main__":
    for load in ([3, 1, 0] if "--reverse" in sys.argv else [0, 1, 3]):
        paired(Path(sys.argv[1]), load)
