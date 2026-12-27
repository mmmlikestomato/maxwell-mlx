"""Tail latency, RSS and numerical checks for point-source Metal workspaces."""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from perf28 import pressure, setup

PHASES = ("prepare", "upload", "submit", "wait", "gpu", "download")


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def run(root, kind, load):
    sim, src, n = setup("pml")
    names = ["resident", "prepared"] if kind == "pair" else [kind]
    count = 10000 if kind == "pair" else 3000
    samples = np.empty((count, len(names), 7))
    peaks = []
    calls = {}
    for name in names:
        if name == "resident":
            calls[name] = lambda: sim.run(n, [src], engine="resident")
        else:
            plan = sim.prepare_point(src, n)
            out = plan.allocate()
            calls[name] = lambda plan=plan, out=out: plan.run(out=out)
    with pressure(load):
        for i in range(-20, count):
            fields = []
            for j in range(len(names)) if i % 2 else reversed(range(len(names))):
                start = time.perf_counter_ns()
                result = calls[names[j]]()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if i >= 0:
                    samples[i, j, 0] = elapsed
                    for k, phase in enumerate(PHASES, 1):
                        samples[i, j, k] = result.dispatch_stats[phase + "_s"] * 1000
                fields.append(result.final_fields)
                del result
            if len(names) == 2:
                for key, v in fields[0].items():
                    if not np.array_equal(v, fields[1][key]):
                        raise AssertionError((load, i, key))
                del v
            if i >= 0 and (i + 1) % 500 == 0:
                peaks.append(rss())
            if i >= 0 and (i + 1) % 2000 == 0:
                print(kind, load, i + 1, peaks[-1], flush=True)
            del fields
    peak = rss()
    pct = np.percentile(samples, [50, 90, 99, 99.9, 100], axis=0)
    data = {
        "names": names,
        "load": load,
        "columns": ["wall", *PHASES],
        "peak_mib": peak,
        "peak_trace": peaks,
        "percentiles": pct.tolist(),
        "worst": [],
    }
    for j in range(len(names)):
        idx = np.argsort(samples[:, j, 0])[-10:][::-1]
        data["worst"].append([[int(i), *samples[i, j]] for i in idx])
    if len(names) == 2:
        a, b, c = np.percentile(
            samples[:, :, 0].reshape(5, -1, 2), [50, 90, 99.9], axis=1
        )
        data["wins"] = int(np.sum(c[:, 1] < c[:, 0]))
        data["stable"] = int(
            np.sum((b[:, 1] < b[:, 0]) & ((b / a)[:, 1] < (b / a)[:, 0]))
        )
    np.savez_compressed(root / f"{kind}-{load}.npz", ms=samples)
    (root / f"{kind}-{load}.json").write_text(json.dumps(data, allow_nan=False))
    print(
        kind,
        load,
        np.round(pct[:, :, 0].T, 3).tolist(),
        data.get("wins"),
        data.get("stable"),
        flush=True,
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
