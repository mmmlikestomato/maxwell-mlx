"""Plot the frozen S-bend grid comparison from the GUI46 results."""
import json
from pathlib import Path
import sys

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


def main():
    source = Path(sys.argv[1])
    rows = json.loads(source.read_text())
    fig = Figure(figsize=(10.5, 6.4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    fig.suptitle("S-bend mesh refinement at 1550 nm | fixed port reference planes")
    for case, color in (("original", "#325eab"), ("optimized", "#bd561a")):
        selected = sorted((r for r in rows if r["case"] == case), key=lambda r: -r["pitch_nm"])
        x = [r["pitch_nm"] for r in selected]
        for ax, key, label in zip(
            axes.flat, ("T", "R", "phase_T_rad", "phase_R_rad"),
            ("Transmission (%)", "Reflection (%)", "Transmission phase (rad)",
             "Reflection phase (rad)"), strict=True,
        ):
            y = np.array([r[key] for r in selected])
            y = 100 * y if key in ("T", "R") else np.unwrap(y)
            ax.plot(x, y, "o-", color=color, label=case.capitalize())
            ax.set(xlabel="Grid pitch (nm)", ylabel=label)
            ax.grid(alpha=.22)
    axes[0, 1].set_yscale("log")
    for ax in axes.flat:
        ax.invert_xaxis()
    axes[0, 0].legend()
    fig.savefig(source.with_name("comparison.png"), dpi=160)


if __name__ == "__main__":
    main()
