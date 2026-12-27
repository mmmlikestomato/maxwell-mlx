"""Run each case in a fresh process. Run base first."""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from perf import mlx_run


def report(run, out, name, mx):
    case = name.split("-")[0]
    samples = []
    for _ in range(3 if case != "mzi" else 1):
        run()
    for _ in range(5 if case == "mzi" else 30):
        mx.reset_peak_memory()
        start = time.perf_counter()
        values = run()
        samples.append(
            [1000 * (time.perf_counter() - start), mx.get_peak_memory() / 2**20]
        )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    ref = out / f"{case}-gpu-base.npz"
    if name.endswith("-base"):
        np.savez(ref, *values)
    with np.load(ref) as data:
        errors = [
            float(np.linalg.norm(a - data[k]) / np.linalg.norm(data[k]))
            for a, k in zip(values, data.files)
        ]
    median, p90 = np.percentile(np.array(samples)[:, 0], [50, 90])
    peak = max(x[1] for x in samples)
    print(
        name,
        *np.round([median, p90, p90 / median, peak, rss], 3),
        max(errors),
        flush=True,
    )
    (out / f"{name}.json").write_text(
        json.dumps(
            {
                "samples_ms_mib": samples,
                "p50_ms": median,
                "p90_ms": p90,
                "peak_mib": peak,
                "rss_mib": rss,
                "relative": errors,
            },
            indent=2,
        )
    )
    assert max(errors) < 1e-4


if __name__ == "__main__":
    mlx_run(Path(sys.argv[1]), sys.argv[2], sys.argv[3], "gpu", report)
