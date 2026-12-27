"""Replot the grid comparison and the independent phase calibration."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    here = Path(__file__).parent
    data = json.loads((here / "results.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.6), layout="constrained")
    fig.suptitle(
        "Frozen dual MZI   /   grid sensitivity and phase correction",
        fontsize=16,
        weight="bold",
    )
    colors = ["#156976", "#b74e19"]
    for i, (tag, label) in enumerate(
        (("original", "7.960 µm"), ("adjusted", "7.677 µm"))
    ):
        values = [
            data[tag][grid]["performance"]["center"]["minimum"] * 100
            for grid in ("40", "20")
        ]
        left.plot(
            [0, 1], values, "o-", lw=2.5, color=colors[i], markersize=8, label=label
        )
        for k, value in enumerate(values):
            left.annotate(
                f"{value:.2f}%",
                (k, value),
                xytext=((8 if not k else -8), (9 if value > 50 else -15)),
                textcoords="offset points",
                ha="left" if k == 0 else "right",
                weight="bold",
                color=colors[i],
            )
        errors = data[tag]["20"]["phase_error"]
        y = [errors[t]["max"] for t in ("uncorrected", "from_40nm", "calibrated")]
        bars = right.bar(
            np.arange(3) + 0.19 * (2 * i - 1),
            y,
            width=0.36,
            color=colors[i],
            label=label,
        )
        right.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    left.set_xticks([0, 1], ["40 nm", "20 nm"])
    left.set(
        xlim=(-0.13, 1.13),
        ylim=(-1, 105),
        ylabel="Worst target power (%)",
        xlabel="Grid spacing",
    )
    left.axhline(85, color="#65778a", linestyle="--", lw=1)
    left.text(0.5, 87, "85% target", color="#526270", ha="center", fontsize=9)
    left.set_title(
        "A   Full-device FDFD  /  three etch states",
        loc="left",
        weight="bold",
        fontsize=11,
    )
    right.set_xticks(range(3), ["No correction", "40 nm factors", "20 nm factors"])
    right.set_ylim(0, 2.52)
    right.set(
        ylabel="Max. absolute phase error (rad)",
        xlabel="Correction applied to the 20 nm model",
    )
    right.set_title(
        "B   Isolated bend  /  ±5 nm holdout", loc="left", weight="bold", fontsize=11
    )
    right.legend(frameon=False, ncol=2, loc="upper center", title="Path difference")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8ef")
    fig.savefig(here / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
