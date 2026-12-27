"""Balanced AB/BA comparisons of synchronized short simulations."""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from perf import Wave, problem

from maxwell_mlx.core import PointSource2D, YeeGrid2D
from maxwell_mlx.fdtd import FDTD2D


def paired(case):
    eps, _, point, dx, p, wave = problem(case)
    grid = YeeGrid2D(*eps.shape, dx, npml_x=p, npml_y=p)
    solver = FDTD2D(grid, eps_r=eps)
    sources = [PointSource2D(*point, Wave(wave[:, 0]))]
    engines = ["tiled", "auto"]
    samples = np.zeros((5, 40, 2, 2))
    for block in range(5):
        for i in range(-4, 40):
            results = {}
            for j in (0, 1) if (block + i) % 2 else (1, 0):
                mx.reset_peak_memory()
                start = time.perf_counter()
                fields = solver.run(len(wave), sources, engine=engines[j]).final_fields
                elapsed = 1000 * (time.perf_counter() - start)
                if i >= 0:
                    samples[block, i, j] = elapsed, mx.get_peak_memory() / 2**20
                results[j] = fields
            for key in ("Ez", "Hx", "Hy"):
                np.testing.assert_array_equal(results[0][key], results[1][key])
    p50, p90 = np.percentile(samples[:, :, :, 0], [50, 90], axis=1)
    ratio = p90 / p50
    passed = int(np.sum((ratio[:, 1] < ratio[:, 0]) & (p90[:, 1] < p90[:, 0])))
    print(
        case,
        passed,
        np.percentile(samples[:, :, :, 0], [50, 90], axis=(0, 1)),
        samples[:, :, :, 1].max(axis=(0, 1)),
        flush=True,
    )
    return {
        "engines": engines,
        "passed_blocks": passed,
        "p50": p50.tolist(),
        "p90": p90.tolist(),
        "ratio": ratio.tolist(),
        "samples_ms_mib": samples.tolist(),
    }


if __name__ == "__main__":
    mx.set_default_device(mx.gpu)
    for case in ["pec", "pml"]:
        (Path(sys.argv[1]) / f"{case}.json").write_text(
            json.dumps(paired(case), allow_nan=False)
        )
