"""Recompute both frozen GUI45 S bends at fixed physical references."""
import json
from pathlib import Path
import sys

import numpy as np

from maxwell_mlx.studio.diagnostics import sites
from maxwell_mlx.studio.photonics import matrix, resample


def main():
    root = Path(__file__).resolve().parents[1]
    rows = []
    for dx in (.04, .032, .025, .02, .018, .016):
        for name in ("original", "optimized"):
            path = root / "docs/devlog/gui45_data" / f"{name}.mxsim"
            d = resample(json.loads(path.read_text()), dx)
            *_, a, b = sites(d)
            raw = matrix(d, 1.55, node_limit=410000)
            fixed = matrix(d, 1.55, reference_um=(2.24, 10.56), node_limit=410000)
            np.testing.assert_allclose(abs(fixed), abs(raw), atol=1e-12)
            row = {
                "case": name, "pitch_nm": dx * 1000, "grid": [d["nx"], d["ny"]],
                "sample_um": [a * dx, b * dx],
                "T": float(abs(fixed[1, 0]) ** 2), "R": float(abs(fixed[0, 0]) ** 2),
                "phase_T_raw_rad": float(np.angle(raw[1, 0])),
                "phase_T_rad": float(np.angle(fixed[1, 0])),
                "phase_R_rad": float(np.angle(fixed[0, 0])),
                "S_real": fixed.real.tolist(), "S_imag": fixed.imag.tolist(),
            }
            rows.append(row)
            print(row, flush=True)
            Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
