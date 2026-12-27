"""Plot the measured ratios without rerunning the solvers."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1] / "docs/devlog/perf_data"
    rows = json.loads((root / "final.json").read_text())
    grad = json.loads((root / "initial.json").read_text())
    pairs = [
        (rows[c + "-gpu-base"], rows[c + "-gpu-metal"])
        for c in ("pec", "pml", "emc", "mzi", "batch")
    ]
    pairs.append((grad["grad-1024-0"], grad["grad-1024-32"]))
    names = ["PEC", "CPML", "EMC shield", "MZI", "4 drives", "Gradient  /  1024"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    fig.suptitle(
        "Apple M3    /    TMz, float32    /    matched workloads",
        weight="bold",
        fontsize=16,
    )
    for i, ax in enumerate(axes):
        key = ("median_s", "mlx_peak_mib")[i]
        ratio = np.array([b[key] / a[key] for a, b in pairs])
        if i == 0:
            ratio = 1 / ratio
        labels = [f"{v:.2f}×" if i == 0 else f"{100 * (v - 1):+.1f}%" for v in ratio]
        bars = ax.barh(
            names,
            ratio,
            color=["#00796b" if (v > 1) == (i == 0) else "#c95430" for v in ratio],
            height=0.57,
        )
        ax.bar_label(bars, labels, padding=6, fontsize=11)
        ax.axvline(1, color="#455a64", ls="--", lw=1)
        ax.set_xlim(0, ratio.max() * 1.25)
        ax.invert_yaxis()
        ax.set_title(
            ("Speedup   /   warm median", "MLX peak   /   baseline = 1")[i],
            fontsize=12,
            pad=14,
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        if i:
            ax.set_yticklabels([])
    fig.savefig(root / "comparison.png", dpi=155)


if __name__ == "__main__":
    main()
