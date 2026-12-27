"""Replot PERF25 held-out latency and process measurements."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def data(name):
    return json.loads((root / (name + ".json")).read_text())


def series(name):
    return np.asarray(data(name)["samples"])


root = Path(sys.argv[1])
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
fig.suptitle(
    "Apple M3   /   PERF22 reuse vs. calibrated auto", fontsize=17, weight="bold"
)
for index, ax in enumerate(axes.flat):
    title = [
        "CPML latency   (ms)",
        "MZI median   (ms)",
        "Process peak RSS   (MiB)  ·  first order",
        "Process peak RSS   (MiB)  ·  reversed",
    ][index]
    ax.set_title(title, loc="left", weight="bold", pad=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    labels = [
        ["P50", "P90", "P99"],
        ["Total 1", "Wait 1", "Total 2", "Wait 2"],
        ["PEC", "CPML", "MZI"],
        ["PEC", "CPML", "MZI"],
    ][index]
    y = np.arange(len(labels))
    for j, e in enumerate(("reuse", "auto")):
        if index == 0:
            vals = np.percentile(series("pml-reuse-auto")[:, :, j, 0], [50, 90, 99])
        elif index == 1:
            vals = [
                np.median(series(f"{i}/mzi-{e}")[:, :, :, k])
                for i in [1, 2]
                for k in [0, 4]
            ]
        else:
            vals = [data(f"{index - 1}/{c}-{e}")["rss"] for c in ["pec", "pml", "mzi"]]
        bars = ax.barh(
            y + 0.32 * j, vals, height=0.28, color=["#586D91", "#008476"][j], label=e
        )
        ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_yticks(y + 0.16, labels)
    ax.invert_yaxis()
    ax.margins(x=0.22, y=0.22)
    ax.legend(loc="lower right", frameon=False, ncols=2, fontsize=9)
fig.savefig(root / "comparison.png", dpi=150)
