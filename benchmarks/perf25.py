"""Calibrate warmed forward paths; no calibration in production runs."""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from perf import Wave, problem

from maxwell_mlx.core import PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D
from maxwell_mlx.policy import runtime_key, workload_key


def choose(samples, small):
    def score(rows):
        wall, wait = np.asarray(rows).T
        if small:
            return 0.25 * np.median(wall) + 0.75 * np.percentile(wall, 99)
        return 0.8 * np.median(wall) + 0.2 * np.median(wait)

    return min(samples, key=lambda k: score(samples[k]))


def calibrate(out):
    mx.set_default_device(mx.gpu)
    profile = {"runtime": runtime_key(), "choices": {}}
    for case in ("pml", "pec", "mzi"):
        eps, _, pt, dx, p, w = problem(case)
        grid = YeeGrid2D(*eps.shape, dx, npml_x=p, npml_y=p)
        sim = FDTD2D(grid, eps_r=eps)
        src = PointSource2D(*pt, Wave(w[:, 0]))
        small = case != "mzi"
        samples = {e: [] for e in ("pipeline", "reuse", "stream")}
        engines = list(samples)
        ref = None
        for i in range(-2, 300 if small else 6):
            order = engines[i % 3 :] + engines[: i % 3]
            for e in order if i % 2 else reversed(order):
                t = time.perf_counter()
                r = sim.run(len(w), [src], engine=e)
                wall = 1000 * (time.perf_counter() - t)
                if i >= 0:
                    samples[e].append([wall, 1000 * r.dispatch_stats["wait_s"]])
                elif ref is None:
                    ref = r.final_fields
                else:
                    for k, v in r.final_fields.items():
                        np.testing.assert_array_equal(v, ref[k])
        winner = choose(samples, small)
        profile["choices"][workload_key(grid, len(w), src)] = winner
        (out / f"cal-{case}.json").write_text(json.dumps(samples, allow_nan=False))
        print(
            case,
            winner,
            {
                k: np.round(np.percentile(np.array(v)[:, 0], [50, 99]), 3).tolist()
                for k, v in samples.items()
            },
            flush=True,
        )
    (out / "profile.json").write_text(json.dumps(profile, indent=2))


if __name__ == "__main__":
    calibrate(Path(sys.argv[1]))
