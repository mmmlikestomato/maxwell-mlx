"""Replot PERF11–15 from archived measurements."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1] / "docs/devlog/perf15_data"

    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    rows = read("release")
    public = read("interface")
    groups = ("pec", "pml", "emc", "mzi", "batch")
    colors = ("#8798b0", "#3e6ba2", "#008473")
    fig, ax = plt.subplots(1, 3, figsize=(14, 5.25), layout="constrained")
    fig.suptitle(
        "Apple M3    /    TMz  •  float32    /    five warm runs per configuration",
        fontsize=16,
        weight="bold",
    )
    for j, (heading, data, keys, names) in enumerate(
        [
            ("Forward speedup", rows, groups, ["PEC", "CPML", "EMC", "MZI", "4 drives"]),
            (
                "MLX peak   /   MiB",
                rows,
                groups,
                ["PEC", "CPML", "EMC", "MZI", "4 drives"],
            ),
            (
                "Simulation.run speedup",
                public,
                ("pec", "pml", "mzi", "mon"),
                ["PEC", "CPML", "MZI", "Monitors"],
            ),
        ]
    ):
        a = ax[j]
        y = np.arange(len(keys))
        modes = (1, 2) if j == 0 else (0, 1, 2) if j == 1 else (2,)
        for i, k in enumerate(modes):
            suffix = ("base", "metal", "tiled")[k]
            values = []
            for key in keys:
                v = data[key + "-gpu-" + suffix]
                base = data[key + "-gpu-base"]
                assert v["passed"]
                values.append(
                    v["mlx_peak_mib"] if j == 1 else base["median_s"] / v["median_s"]
                )
            w = 0.75 / len(modes)
            rect = a.barh(
                y + (i - (len(modes) - 1) / 2) * w,
                values,
                w * 0.9,
                color=colors[k],
                label=("Original", "PERF10", "Tiled")[k],
            )
            a.bar_label(rect, fmt="%.1f" if j == 1 else "%.2f×", padding=3, fontsize=9)
        a.set_yticks(y, names)
        a.set_title(heading, weight="bold", pad=16)
        a.invert_yaxis()
        a.spines[:].set_visible(False)
        a.tick_params(length=0)
        if j == 1:
            a.set_xlim(0, 420)
        else:
            a.axvline(3, ls="--", color="#ac6127", lw=1)
            a.set_xlim(0, 11 if not j else 5.9)
        a.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.05),
            ncol=3,
            fontsize=9,
        )
    fig.savefig(root / "comparison.png", dpi=145)


if __name__ == "__main__":
    main()
