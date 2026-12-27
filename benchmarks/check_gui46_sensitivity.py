"""One-factor-at-a-time sensitivity at fixed TMz modal reference planes."""
import json
from pathlib import Path
import sys

import numpy as np

from maxwell_mlx.studio.cad import parameters, raster
from maxwell_mlx.studio.photonics import matrix, resample
from maxwell_mlx.studio.model import material


def averaged_bend(d, samples):
    """Average epsilon around the curved portion. Keep straight port profiles fixed."""
    dx = d["dx"]
    baseline = material(d)
    result = np.zeros_like(baseline, dtype=float)
    offsets = ((np.arange(samples) + .5) / samples - .5) * dx
    lead = parameters(d["cad"]["params"])["lead"]
    # Blend over 0.24 µm centered on each tangent transition to preserve
    # the existing straight-lead discretization without a grid-step switch.
    x = dx * np.arange(d["nx"])
    weight = np.clip((np.minimum(x, 12.8 - x) - lead + .12) / .24, 0, 1)
    for ox in offsets:
        for oy in offsets:
            grid = np.ones_like(baseline)
            raster(d, grid, offset=(ox, oy))
            result += grid
    result /= samples**2
    # Keep transverse PML material identical to the point-sampled control.
    p = d["pml"] + 1
    result[:, :p] = baseline[:, :p]
    result[:, -p:] = baseline[:, -p:]
    return baseline + weight[:, None] * (result - baseline)


def main():
    root = Path(__file__).resolve().parents[1]
    result = []
    for dx in (.025, .02, .016):
        for case in ("original", "optimized"):
            path = root / "docs/devlog/gui45_data" / f"{case}.mxsim"
            d = resample(json.loads(path.read_text()), dx)
            group = sys.argv[2] if len(sys.argv) > 2 else "all"
            configs = []
            if group in ("all", "area"):
                configs.extend(
                    (f"area{samples}", {"eps_override": averaged_bend(d, samples)})
                    for samples in (4, 8)
                )
            if group == "all":
                configs.extend([
                    ("node", {}),
                    ("pml_weak", {"pml_r0": 1e-5}),
                    ("pml_strong", {"pml_r0": 1e-11}),
                    ("pml_order4", {"pml_order": 4}),
                ])
            if group == "thickness":
                configs = [("pml_thin", {"pml_cells": round(.72 / dx)})]
            for label, kwargs in configs:
                s = matrix(d, 1.55, reference_um=(2.24, 10.56), node_limit=410000, **kwargs)
                row = {"case":case,"pitch_nm":1000*dx,"variant":label,
                       "real":s.real.tolist(),"imag":s.imag.tolist()}
                result.append(row)
                print(row, flush=True)
                Path(sys.argv[1]).write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
