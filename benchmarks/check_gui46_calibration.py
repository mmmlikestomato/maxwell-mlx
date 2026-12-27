"""Fixed-plane differential phase with a same-grid straight guide."""
import json
from pathlib import Path
import sys

import numpy as np

from check_gui46_sensitivity import averaged_bend
from maxwell_mlx.studio.photonics import matrix, resample


def encode(z):
    return [float(z.real), float(z.imag)]


def main():
    root = Path(__file__).resolve().parents[1]
    archive = root / "docs/devlog"
    saved = json.loads((archive / "gui46b_data/results.json").read_text())
    rows = []
    options = {"reference_um": (2.24, 10.56), "node_limit": 530000}
    for dx in (.025, .02, .016, .014):
        original = json.loads((archive / "gui45_data/original.mxsim").read_text())
        straight = matrix(resample(original, dx), 1.55, straight=True, **options)
        for case in ("original", "optimized"):
            project = json.loads((archive / f"gui45_data/{case}.mxsim").read_text())
            d = resample(project, dx)
            for scheme in ("node", "area8"):
                if dx == .014:
                    eps = averaged_bend(d, 8) if scheme == "area8" else None
                    s = matrix(d, 1.55, eps_override=eps, **options)
                else:
                    old = next(r for r in saved if (
                        r["case"], r["pitch_nm"], r["variant"]
                    ) == (case, 1000 * dx, scheme))
                    s = np.array(old["real"]) + 1j * np.array(old["imag"])
                t, r = s[1, 0], s[0, 0]
                row = {
                    "pitch_nm": 1000 * dx, "case": case, "scheme": scheme,
                    "grid": [d["nx"], d["ny"]], "T": float(abs(t)**2),
                    "S21": encode(t), "S11": encode(r),
                    "straight_S21": encode(straight[1, 0]),
                    "straight_S11": encode(straight[0, 0]),
                    "phase_raw": float(np.angle(t)),
                    "phase_calibrated": float(np.angle(t / straight[1, 0])),
                    "reflection_residual": encode(r - straight[0, 0]),
                }
                rows.append(row)
                print(row, flush=True)
                Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
