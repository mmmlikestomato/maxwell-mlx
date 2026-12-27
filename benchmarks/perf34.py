"""Measure request latency separately from FIFO throughput and end-to-end delay."""

import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from perf28 import pressure, setup

KEYS = [
    "prepare",
    "upload",
    "submit",
    "wait",
    "gpu",
    "download",
    "queue",
    "completion_tail",
    "notify",
    "resume",
    "pickup",
]


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def run(root, mode, workers):
    sim, src, n = setup("pml")
    plan = sim.prepare_point(src, n)
    paired = mode == "pair"
    names = ["sync", "async"] if paired else [mode]
    count = 10000 if paired else 3000
    slots = 2 if mode == "fifo" else 1
    completion = os.environ.get("PERF34_COMPLETION", "callback")
    stream = plan.stream(slots, completion=completion) if mode != "sync" else None
    outputs = [plan.allocate() for _ in names]
    raw = np.empty((count, len(names), 1 + len(KEYS)))
    peaks = []
    with pressure(workers):
        for i in range(-20, count):
            if i == 0:
                start = time.perf_counter()
            for j in range(len(names)) if i % 2 else reversed(range(len(names))):
                name = names[j]
                t = time.perf_counter()
                if name == "sync":
                    r = plan.run(out=outputs[j])
                elif name == "async":
                    stream.submit()
                    r = stream.receive(out=outputs[j])
                else:
                    if i in (-20, 0):
                        stream.submit()
                    if i not in (-1, count - 1):
                        stream.submit()
                    r = stream.receive(out=outputs[j])
                ms = (
                    (time.perf_counter() - t) * 1000
                    if name != "fifo"
                    else r.wall_time_s * 1000
                )
                if i >= 0:
                    raw[i, j, 0] = ms
                    for k, key in enumerate(KEYS, 1):
                        raw[i, j, k] = 1000 * r.dispatch_stats.get(key + "_s", np.nan)
            if paired:
                for key in outputs[0]:
                    if not np.array_equal(outputs[0][key], outputs[1][key]):
                        raise AssertionError((i, key))
            if (i + 1) % 500 == 0 and i >= 0:
                peaks.append(rss())
            if i >= 0 and (i + 1) % 2000 == 0:
                print(mode, workers, i + 1, peaks[-1], flush=True)
        elapsed = time.perf_counter() - start
        peak = rss()
    if stream:
        stream.close()
    if not paired:
        ref = root / "ref.npz"
        if ref.exists():
            with np.load(ref) as f:
                for key, v in outputs[0].items():
                    np.testing.assert_array_equal(f[key], v)
        else:
            np.savez(ref, **outputs[0])
    pct = np.percentile(raw[:, :, 0], [50, 90, 99, 99.9, 100], axis=0)
    data = {
        "names": names,
        "completion": completion,
        "workers": workers,
        "columns": ["wall", *KEYS],
        "rss": peak,
        "trace": peaks,
        "percentiles": pct.tolist(),
        "calls_s": None if paired else count / elapsed,
    }
    if paired:
        a, b, c = np.percentile(raw[:, :, 0].reshape(5, -1, 2), [50, 90, 99.9], axis=1)
        data["wins"] = int(np.sum(c[:, 1] < c[:, 0]))
        data["stable"] = int(
            np.sum((b[:, 1] < b[:, 0]) & ((b / a)[:, 1] < (b / a)[:, 0]))
        )
    key = f"{mode}-{workers}"
    np.savez_compressed(root / (key + ".npz"), ms=raw)
    (root / (key + ".json")).write_text(json.dumps(data, allow_nan=False))
    print(
        key,
        np.round(pct.T, 3).tolist(),
        data.get("wins"),
        data.get("stable"),
        data["calls_s"],
        flush=True,
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
