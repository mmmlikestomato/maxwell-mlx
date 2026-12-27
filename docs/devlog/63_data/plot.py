"""Replot the calibrated dual MZI layout and worst-case full-device powers."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    here = Path(__file__).parent
    sys.path.insert(0, str(here.resolve().parents[2] / "examples/demux"))
    from layout import layout

    design = json.loads((here / "geometry.json").read_text())
    eps, y = layout(design["split"]["splitter"], design["adjusted"]["delay"], 0)
    fig, axes = plt.subplots(
        2, 1, figsize=(11, 6), height_ratios=[1, 1.3], layout="constrained"
    )
    a, b = axes
    a.imshow(
        eps.T,
        origin="lower",
        extent=[0, len(eps) * 0.04, y[0] - 0.02, y[-1] + 0.02],
        cmap="Greys",
        interpolation="bilinear",
    )
    a.set_title(
        "Dual MZI   /   Nominal geometry, 7.677 µm path difference",
        loc="left",
        weight="bold",
    )
    a.set(xlabel="x (µm)", ylabel="y (µm)")
    data = json.loads((here / "center.json").read_text())
    rows = [data["mzi"]["dc"], data["layout"], data["tuned"]]
    for j, key in enumerate(("minimum", "leak")):
        bars = b.bar(
            np.arange(3) + 0.19 * (2 * j - 1),
            [r[key] * 100 for r in rows],
            width=0.36,
            color=("#007f85", "#bc591a")[j],
            label=("Minimum target", "Maximum leakage")[j],
        )
        b.bar_label(bars, fmt="%.1f", padding=2)
    b.set_xticks(
        np.arange(3),
        labels=["Directional coupler", "MZI   /   initial", "MZI   /   adjusted"],
    )
    b.set(ylabel="Power (%)", ylim=(0, 100))
    b.set_title(
        "Full-device FDFD   /   1500 and 1550 nm, three etch states, 40 nm grid",
        loc="left",
        weight="bold",
    )
    b.legend(ncol=2, frameon=False)
    b.spines[["top", "right"]].set_visible(False)
    b.set_axisbelow(True)
    b.grid(axis="y", color="#eeeeee")
    fig.savefig(here / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
