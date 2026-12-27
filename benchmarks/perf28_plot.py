"""Replot PERF28 held-out samples without Metal."""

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
fig, axes = plt.subplots(
    2, 2, figsize=(11.5, 8), height_ratios=[1, 1.5], layout="constrained"
)
fig.suptitle(
    "Apple M3   /   CPML latency and process peak memory", fontsize=17, weight="bold"
)
cases = ["tiny", "square", "pec", "pml", "wide", "large", "mzi"]
for index, ax in enumerate(axes.flat):
    title = [
        "CPML median   (ms)",
        "CPML P99   (ms)",
        "Peak RSS   (MiB)  ·  baseline first",
        "Peak RSS   (MiB)  ·  new path first",
    ][index]
    ax.set_title(title, loc="left", weight="bold", pad=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    labels = (
        ["+0 CPU", "+1 CPU", "+3 CPU"]
        if index < 2
        else [
            "96 × 80",
            "128 × 128",
            "192 PEC",
            "192 CPML",
            "256 × 192",
            "320 × 256",
            "MZI",
        ]
    )
    y = np.arange(len(labels))
    for j, e in enumerate(("before", "after")):
        if index < 2:
            vals = [data(f"load-{i}")["percentiles"][index * 2][j] for i in [0, 1, 3]]
        else:
            vals = [data(f"{index - 1}/{c}-{e}")["rss"] for c in cases]
        bars = ax.barh(
            y + 0.36 * j,
            vals,
            height=0.31,
            color=["#586D91", "#008476"][j],
            label=["PERF25", "PERF28"][j],
        )
        ax.bar_label(bars, fmt="%.2f" if index < 2 else "%.1f", padding=4, fontsize=9)
    ax.set_yticks(y + 0.18, labels)
    ax.invert_yaxis()
    ax.margins(x=0.2, y=0.14 if index > 1 else 0.21)
    ax.legend(loc="lower right", frameon=False, ncols=2, fontsize=9)
fig.savefig(root / "comparison.png", dpi=150)
