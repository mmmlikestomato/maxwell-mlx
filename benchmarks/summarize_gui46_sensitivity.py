"""Summarize controlled deltas and fine-grid changes from complex S matrices."""
import json
from pathlib import Path
import sys

import numpy as np


def difference(a, b):
    return {
        "T_pp": float(100 * abs(abs(a[1, 0])**2 - abs(b[1, 0])**2)),
        "phase_rad": float(abs(np.angle(a[1, 0] * b[1, 0].conjugate()))),
        "R_pp": float(100 * abs(abs(a[0, 0])**2 - abs(b[0, 0])**2)),
        "complex_reflection": float(abs(a[0, 0] - b[0, 0])),
    }


def main(folder):
    rows = sum((json.loads((folder / f).read_text()) for f in ("results.json", "thickness.json")), [])
    data = {(r["case"], r["pitch_nm"], r["variant"]):
            np.array(r["real"]) + 1j * np.array(r["imag"]) for r in rows}
    out = {}
    for case in ("original", "optimized"):
        out[case] = {}
        for pitch in (25., 20., 16.):
            baseline = data[case, pitch, "node"]
            pml = [difference(data[case, pitch, key], baseline)
                   for key in ("pml_weak", "pml_strong", "pml_order4", "pml_thin")]
            out[case][str(pitch)] = {
                "pml_max": {k: max(x[k] for x in pml) for k in pml[0]},
                "area8_vs_node": difference(data[case, pitch, "area8"], baseline),
                "area8_vs_area4": difference(data[case, pitch, "area8"], data[case, pitch, "area4"]),
            }
        out[case]["grid_20_vs_16"] = {
            key: difference(data[case, 20., key], data[case, 16., key])
            for key in ("node", "area8")
        }
    (folder / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    plot(folder, out)


def plot(folder, summary):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    figure = Figure(figsize=(10, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    figure.suptitle("S-bend sensitivity at 1550 nm | fixed port reference planes")
    pitches = [25, 20, 16]
    for i, case in enumerate(("original", "optimized")):
        for j, (metric, label) in enumerate((
            ("phase_rad", "Transmission phase change (rad)"),
            ("complex_reflection", "Complex reflection change |ΔS11|"),
        )):
            ax = axes[i, j]
            for key, title, color in (
                ("area8_vs_node", "Curve area average vs node", "#b9541e"),
                ("pml_max", "Largest PML change", "#2c65a5"),
            ):
                delta = [summary[case][str(float(x))][key][metric] for x in pitches]
                ax.semilogy(pitches, delta, "o-", color=color, label=title)
            ax.set(title=case.capitalize(), xlabel="Grid pitch (nm)", ylabel=label)
            ax.set_xticks(pitches)
            ax.invert_xaxis()
            ax.grid(alpha=.22, which="both")
    axes[0, 0].legend()
    figure.savefig(folder / "comparison.png", dpi=160)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
