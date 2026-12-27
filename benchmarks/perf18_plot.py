"""Replot archived synchronized M3 measurements."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1])


def read(name):
    return json.loads((root / (name + ".json")).read_text())


fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), layout="constrained")
fig.suptitle("Apple M3    /    2D TMz    /    Float32", fontsize=17, weight="bold")
for ax, title, unit in zip(
    axes.flat,
    [
        "Median forward time",
        "P90 / median",
        "Peak MLX allocation",
        "CPML reverse sweep",
    ],
    ["ms", "ratio", "MiB", "ms"],
    strict=True,
):
    ax.set_title(f"{title}   ({unit})", loc="left", weight="bold", pad=12)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    reverse = ax is axes[1, 1]
    labels = ["256 steps", "1024 steps"] if reverse else ["PEC", "CPML"]
    y = np.arange(2)
    for j, color in enumerate(["#657795", "#00867C"]):
        if reverse:
            mode = ["standard", "metal"][j]
            vals = [1000 * read(f"cpml-{n}-{mode}")["median_s"][2] for n in [256, 1024]]
            label = ["MLX VJP", "Metal"][j]
        else:
            mode = ["tiled-api", "auto"][j]
            rows = [read(f"{c}-gpu-{mode}") for c in ["pec", "pml"]]
            vals = [
                r["p90_ms"] / r["p50_ms"]
                if unit == "ratio"
                else r["peak_mib" if unit == "MiB" else "p50_ms"]
                for r in rows
            ]
            label = ["PERF15", "Auto"][j]
        bars = ax.barh(y + 0.32 * j, vals, height=0.28, color=color, label=label)
        ax.bar_label(bars, fmt="%.3f" if unit == "ratio" else "%.2f", padding=4)
    ax.set_yticks(y + 0.16, labels)
    ax.invert_yaxis()
    ax.margins(x=0.18, y=0.24)
    ax.legend(loc="lower right", frameon=False, ncols=2, fontsize=9)
fig.savefig(root / "comparison.png", dpi=150)
