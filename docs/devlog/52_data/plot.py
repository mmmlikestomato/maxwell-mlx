"""Replot M52–63 numerical archives, without re-running the solvers."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text())


def plot():
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), layout="constrained")
    fig.suptitle(
        "Wavelength routing   /   numerical checks", fontsize=17, weight="bold"
    )
    a, b, c = axes
    rows = read("windows64000")["rows"]
    colors = ["#576475", "#027d86", "#ce621e"]
    for i, name in enumerate(("Original", "Weakest state", "Joint")):
        a.plot(
            [r["steps"] // 1000 for r in rows],
            [r["minimum"][i] * 100 for r in rows],
            label=name,
            color=colors[i],
            marker="o",
            ms=4,
        )
    a.set_xscale("log", base=2)
    a.set_xticks([2, 4, 8, 16, 32, 64], labels=["2", "4", "8", "16", "32", "64"])
    a.set(
        xlabel="Time steps (thousands)",
        ylabel="Minimum transmission (%)",
        ylim=(0, 2.1),
    )
    a.set_title("A   Frozen M51 masks", loc="left", weight="bold")
    a.legend(frameon=False, fontsize=9, loc="lower right")
    models = [read("full"), read("refine")["full"], read("fine")]
    for j, key in enumerate(("minimum", "maximum_leak")):
        heights = [m["center"][key] * 100 for m in models]
        bars = b.bar(
            np.arange(3) + 0.19 * (2 * j - 1),
            heights,
            width=0.36,
            color=colors[j + 1],
            label=["Min. target", "Max. leakage"][j],
        )
        b.bar_label(bars, fmt="%.1f", fontsize=9, padding=2)
    b.set_xticks(
        range(3), labels=["Initial\n40 nm", "Revised\n40 nm", "Revised\n20 nm"]
    )
    b.set_ylim(0, 100)
    b.set_ylabel("Power (%)")
    b.set_title("B   Two-channel FDFD", loc="left", weight="bold")
    b.legend(ncol=2, frameon=False, fontsize=9)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8ef")
    t = np.array(read("components")["power"])[0] * 100
    c.imshow(t, cmap="Blues", vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(t):
        c.text(
            j,
            i,
            f"{v:.1f}",
            ha="center",
            va="center",
            weight="bold" if i == j else "normal",
            color="white" if v > 55 else "#123354",
        )
    c.set_title("C   Nominal cascade (%)", loc="left", weight="bold")
    c.set_xticks(range(4), labels=["1", "2", "3", "4"])
    c.set_yticks(range(4), labels=["1450", "1500", "1550", "1600"])
    c.set(xlabel="Output port", ylabel="Wavelength (nm)")
    fig.savefig(Path(__file__).with_name("results.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    plot()
