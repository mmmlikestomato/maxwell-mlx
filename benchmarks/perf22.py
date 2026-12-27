"""Interleaved tail latency and isolated process memory measurements."""

import json
import resource
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from perf import Wave, problem

from maxwell_mlx.core import PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D


def run(out, case, engines, *, schedule=None):
    mx.set_default_device(mx.gpu)
    eps, _, pt, dx, p, w = problem(case)
    solver = FDTD2D(YeeGrid2D(*eps.shape, dx, npml_x=p, npml_y=p), eps_r=eps)
    sources = [PointSource2D(*pt, Wave(w[:, 0]))]
    paired = len(engines) == 2
    rounds, warm, reps = schedule or (
        (5, 4, 40) if paired else (1, 1, 5) if case == "mzi" else (1, 4, 40)
    )
    samples = np.empty((rounds, reps, len(engines), 11))
    for block in range(rounds):
        for i in range(-warm, reps):
            results = []
            for j in (
                range(len(engines))
                if (block + i) % 2
                else reversed(range(len(engines)))
            ):
                mx.reset_peak_memory()
                t = time.perf_counter()
                r = solver.run(len(w), sources, engine=engines[j])
                ms = (time.perf_counter() - t) * 1000
                d = r.dispatch_stats
                if i >= 0:
                    samples[block, i, j] = [
                        ms,
                        mx.get_peak_memory() / 2**20,
                        d.get("buffer_bytes", 0) / 2**20,
                        1000 * d["submit_s"],
                        1000 * d["wait_s"],
                        1000 * d["download_s"],
                        d.get("commands", 0),
                        d.get("min_blocks", 0),
                        d.get("max_blocks", 0),
                        1000 * d.get("prepare_s", 0),
                        1000 * d.get("upload_s", 0),
                    ]
                results.append(r.final_fields)
                del r
            if paired:
                for k, v in results[0].items():
                    np.testing.assert_array_equal(v, results[1][k])
            del results
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    # Compare large runs after RSS sampling, outside timing.
    if not paired:
        final = solver.run(len(w), sources, engine=engines[0]).final_fields
        path = out / f"{case}.npz"
        if path.exists():
            with np.load(path) as ref:
                for k, v in final.items():
                    np.testing.assert_array_equal(v, ref[k])
        else:
            np.savez(path, **final)
    a, b = np.percentile(samples[:, :, :, 0], [50, 90], axis=1)
    ratio = b / a
    wins = (
        int(np.sum((b[:, 1] < b[:, 0]) & (ratio[:, 1] < ratio[:, 0])))
        if paired
        else None
    )
    data = {
        "case": case,
        "engines": engines,
        "rss": rss,
        "wins": wins,
        "p50": a.tolist(),
        "p90": b.tolist(),
        "samples": samples.tolist(),
    }
    name = case + "-" + "-".join(engines)
    (out / (name + ".json")).write_text(json.dumps(data, allow_nan=False))
    print(
        name,
        wins,
        rss,
        np.round(np.percentile(samples[:, :, :, 0], [50, 90], axis=(0, 1)), 3).tolist(),
        flush=True,
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
