"""One Metal worker per candidate. CPU pressure processes exit on pipe close."""

import contextlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from perf import Wave, problem

from maxwell_mlx.core import PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D
from maxwell_mlx.policy import runtime_key, workload_key

EXTRA = {
    "tiny": (96, 80, 8),
    "square": (128, 128, 12),
    "wide": (256, 192, 16),
    "large": (320, 256, 20),
}
CASES = ["pml", "pec", *EXTRA, "mzi"]
PRESSURE = """
import hashlib,select,sys
buf=bytes(262144)
print('ready',flush=True)
while not select.select([sys.stdin],[],[],0)[0]:
    hashlib.sha256(buf).digest()
"""


@contextlib.contextmanager
def pressure(n):
    jobs = []
    try:
        for _ in range(n):
            job = subprocess.Popen(
                [sys.executable, "-I", "-c", PRESSURE],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            jobs.append(job)
            assert job.stdout.readline() == b"ready\n"
        yield
    finally:
        for job in jobs:
            job.stdin.close()
            job.stdout.close()
            job.wait()


def setup(case):
    mx.set_default_device(mx.gpu)
    eps, _, pt, dx, p, w = problem(case)
    if case in EXTRA:
        x, y, p = EXTRA[case]
        eps = np.ones((x, y))
        pt = (x // 2, y // 2)
    grid = YeeGrid2D(*eps.shape, dx, npml_x=p, npml_y=p)
    src = PointSource2D(*pt, Wave(w[:, 0]))
    return FDTD2D(grid, eps_r=eps), src, len(w)


def measure(out, case, engine, calibration, budget=None):
    sim, src, n = setup(case)
    keys = workload_key(sim.grid, n, src)
    data = {"runtime": runtime_key(), "key": keys, "engine": engine, "loads": {}}
    options = {"engine": engine}
    if budget is not None:
        options["memory_budget_mib"] = budget
    for load in [0, 1, 3] if case == "pml" and calibration else [0]:
        with pressure(load):
            rows = []
            for i in range(
                -1 if case == "mzi" else -4,
                5 if case == "mzi" else 200 if case == "pml" else 50,
            ):
                start = time.perf_counter()
                r = sim.run(n, [src], **options)
                elapsed = 1000 * (time.perf_counter() - start)
                if i >= 0:
                    rows.append([elapsed, r.dispatch_stats["wait_s"] * 1000])
                fields = r.final_fields
                del r
            data["loads"][str(load)] = rows
    data["rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    ref = out / f"{case}.npz"
    if not ref.exists():
        np.savez(ref, **fields)
    with np.load(ref) as arrays:
        for k, v in fields.items():
            np.testing.assert_array_equal(v, arrays[k])
    name = case + "-" + engine
    (out / (name + ".json")).write_text(json.dumps(data, allow_nan=False))
    print(
        name,
        round(data["rss"], 2),
        np.round(np.percentile(np.array(rows)[:, 0], [50, 99]), 3),
        flush=True,
    )


if __name__ == "__main__":
    measure(
        Path(sys.argv[1]),
        sys.argv[2],
        sys.argv[3],
        sys.argv[4] == "cal",
        float(sys.argv[5]) if len(sys.argv) > 5 else None,
    )
