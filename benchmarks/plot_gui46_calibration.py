"""Show mesh-dependent phase before and after the straight-guide calibration."""
import json
from pathlib import Path
import sys

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np


def main(source):
    rows = json.loads(source.read_text())
    figure = Figure(figsize=(10.5, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    figure.suptitle("S-bend phase at 1550 nm | fixed port reference planes")
    for j, case in enumerate(("original", "optimized")):
        for i, key in enumerate(("phase_raw", "phase_calibrated")):
            ax = axes[i, j]
            for scheme, title, color in (
                ("node", "Node sampling", "#2866a6"),
                ("area8", "8×8 area average", "#bc521a"),
            ):
                selected = [r for r in rows if (r["case"], r["scheme"]) == (case, scheme)]
                x = [r["pitch_nm"] for r in selected]
                y = np.unwrap([r[key] for r in selected])
                ax.plot(x, y, "o-", color=color, label=title)
            ax.set(
                title=f"{case.capitalize()} · {'raw' if i == 0 else 'straight-guide calibrated'}",
                ylabel="Phase (rad)",
                xlabel="Mesh pitch (nm)",
            )
            ax.set_xticks(x)
            ax.invert_xaxis()
            ax.grid(alpha=.22)
    axes[0, 0].legend()
    figure.savefig(source.with_name("comparison.png"), dpi=160)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
