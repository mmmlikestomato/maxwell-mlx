"""Recompute percentiles and plot paired latency and separate process measurements."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(folder, name):
    path = folder / (name + ".json")
    d = json.loads(path.read_text())
    with np.load(path.with_suffix(".npz")) as f:
        wall = f["ms"][:, :, 0]
    pct = np.percentile(wall, [50, 90, 99, 99.9, 100], axis=0)
    np.testing.assert_array_equal(pct, d["percentiles"])
    return d


def draw(root):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
    colors = ["#446184", "#078379", "#cc6725"]
    for row, mode in enumerate(("event", "callback")):
        folder = root / mode
        latency = np.array(
            [read(folder, f"pair-{w}")["percentiles"][3] for w in [0, 1, 3]]
        )
        runs = [
            [read(folder / order, key + "-0") for key in ("sync", "async", "fifo")]
            for order in ["1", "2"]
        ]
        for ax, values, labels, title in [
            (
                axes[row, 0],
                latency,
                ["0 workers", "1 worker", "3 workers"],
                "P99.9   /   ms",
            ),
            (
                axes[row, 1],
                np.array([[v["calls_s"] for v in group] for group in runs]),
                ["Forward", "Reverse"],
                "Throughput   /   solves per second",
            ),
        ]:
            for j, series in enumerate(values.T):
                bars = ax.barh(
                    np.arange(len(labels)) + (j - (values.shape[1] - 1) / 2) * 0.26,
                    series,
                    height=0.22,
                    color=colors[j],
                    label=["Sync", "Async · 1 slot", "Async · 2 slots"][j],
                )
                ax.bar_label(
                    bars,
                    fmt="%.3f" if ax == axes[row, 0] else "%.1f",
                    padding=4,
                    fontsize=10,
                )
            ax.set_yticks(range(len(labels)), labels)
            ax.invert_yaxis()
            ax.set_xlim(0, values.max() * 1.22)
            ax.set_title(
                mode.title() + "   ·   " + title, loc="left", weight="bold", fontsize=12
            )
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0)
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=0.16)
    fig.suptitle(
        "M3   ·   CPML   ·   192 × 160   ·   384 steps",
        x=0.1,
        ha="left",
        weight="bold",
        fontsize=16,
    )
    fig.legend(
        *axes[0, 1].get_legend_handles_labels(),
        loc="upper right",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.99, 0.99),
    )
    fig.tight_layout(rect=(0.01, 0.05, 0.99, 0.96), h_pad=2)
    fig.text(
        0.10,
        0.024,
        "10,000 alternating pairs per load. Throughput uses 3,000 solves per process. Compare within each panel only.",
        color=colors[0],
    )
    fig.savefig(root / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
