"""Replot PERF22 process and latency samples."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(name):
    return json.loads((root / (name + ".json")).read_text())


root = Path(sys.argv[1])
fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), layout="constrained")
fig.suptitle(
    "Apple M3   /   TMz Float32   /   Pipeline vs. Metal buffer reuse",
    fontsize=16,
    weight="bold",
)
cases = ["pec", "pml", "mzi"]
latency = np.array([read(c + "-pipeline-reuse")["samples"] for c in cases[:2]])[
    :, :, :, :, 0
]
for index, ax in enumerate(axes.flat):
    title = [
        "Median latency   (ms)",
        "P90 latency   (ms)",
        "Process peak RSS   (MiB)  ·  first order",
        "Process peak RSS   (MiB)  ·  reversed",
    ][index]
    ax.set_title(title, loc="left", weight="bold", pad=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    labels = ["PEC", "CPML"] if index < 2 else ["PEC", "CPML", "MZI"]
    y = np.arange(len(labels))
    for j, e in enumerate(("pipeline", "reuse")):
        if index < 2:
            vals = np.percentile(latency[:, :, :, j], (50, 90)[index], axis=(1, 2))
        else:
            vals = [read(f"{index - 1}/{c}-{e}")["rss"] for c in cases]
        bars = ax.barh(
            y + 0.32 * j, vals, height=0.28, color=["#586D91", "#008476"][j], label=e
        )
        ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_yticks(y + 0.16, labels)
    ax.invert_yaxis()
    ax.margins(x=0.21, y=0.23)
    ax.legend(loc="lower right", frameon=False, ncols=2, fontsize=9)
fig.savefig(root / "comparison.png", dpi=150)
