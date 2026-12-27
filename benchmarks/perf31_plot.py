"""Replot timed CPML samples and inspect the slowest 0.1% of calls."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def data(name):
    return json.loads((root / (name + ".json")).read_text())


root = Path(sys.argv[1])
loads = (0, 1, 3)
rows = [data(f"pair-{load}") for load in loads]
fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), layout="constrained")
fig.suptitle(
    "CPML   /   Apple M3   /   10,000 paired runs per load", fontsize=16, weight="bold"
)
for index, ax in enumerate(axes.flat):
    title = [
        "Median latency   (ms)",
        "P99.9 latency   (ms)",
        "Median host wait for Metal   (ms)",
        "Process peak RSS   (MiB)",
    ][index]
    ax.set_title(title, loc="left", weight="bold", pad=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    labels = (
        ["+0 CPU", "+1 CPU", "+3 CPU"]
        if index < 3
        else ["Baseline first", "Prepared first"]
    )
    y = np.arange(len(labels))
    for j, e in enumerate(("resident", "prepared")):
        if index < 3:
            vals = [
                d["percentiles"][3 if index == 1 else 0][j][4 if index == 2 else 0]
                for d in rows
            ]
        else:
            vals = [data(f"{i}/{e}-0")["peak_mib"] for i in [1, 2]]
        bars = ax.barh(
            y + 0.36 * j,
            vals,
            height=0.31,
            color=["#586D91", "#008476"][j],
            label=["PERF28", "Prepared"][j],
        )
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
    ax.set_yticks(y + 0.18, labels)
    ax.invert_yaxis()
    ax.margins(x=0.22, y=0.22)
    ax.legend(loc="lower right", frameon=False, ncols=2, fontsize=9)
fig.savefig(root / "comparison.png", dpi=150)
for load, d in zip(loads, rows, strict=True):
    with np.load(root / f"pair-{load}.npz") as archive:
        raw = archive["ms"]
    np.testing.assert_array_equal(
        np.percentile(raw, [50, 90, 99, 99.9, 100], axis=0), d["percentiles"]
    )
    print(load, d["wins"], d["stable"])
    for j, name in enumerate(d["names"]):
        samples = raw[:, j]
        tail = samples[np.argsort(samples[:, 0])[-10:]]
        print(name, "wall", np.round(np.array(d["percentiles"])[:, j, 0], 3))
        print("median", np.round(np.median(samples, axis=0), 4))
        print(
            "slowest ten median",
            np.round(np.median(tail, axis=0), 4),
            "max",
            np.round(tail[-1], 4),
        )
