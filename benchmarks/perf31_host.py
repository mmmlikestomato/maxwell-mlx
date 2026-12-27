"""Profile traced host allocations separately from latency and peak RSS."""

import gc
import json
import sys
import tracemalloc
from pathlib import Path

from perf28 import setup


def profile(fn):
    for _ in range(10):
        fn()
    gc.collect()
    tracemalloc.start()
    try:
        for _ in range(200):
            fn()
        live, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {"live_bytes": live, "peak_bytes": peak}


if __name__ == "__main__":
    sim, src, n = setup("pml")
    plan = sim.prepare_point(src, n)
    out = plan.allocate()
    data = {
        "resident": profile(lambda: sim.run(n, [src], engine="resident")),
        "prepared_owned": profile(plan.run),
        "prepared_reuse": profile(lambda: plan.run(out=out)),
    }
    (Path(sys.argv[1]) / "host.json").write_text(json.dumps(data, indent=2))
    print(data)
