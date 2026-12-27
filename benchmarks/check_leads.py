"""Validate the slab design in two PEC waveguides with modal readout."""

import json
import runpy
from pathlib import Path

import numpy as np

from maxwell_mlx.cell import debye, slab
from maxwell_mlx.core import solve_tmz_slab_mode
from maxwell_mlx.pngf import FDFDGrid2D, solve_tmz_fdfd
from maxwell_mlx.ports import port, scattering


def joint():
    from maxwell_mlx import design as d

    def measure(x):
        n = round(x[2])
        powers = []
        for width in [0.8, 1.2]:
            for f in [0.9, 1.1]:
                neff, _ = solve_tmz_slab_mode(
                    np.ones(round(width / 0.005) - 1), 0.005, f
                )
                for i in [-1, 0, 1]:
                    layers = np.repeat(
                        [debye(f, v, 0.1, 0.1) for v in x[:2]], [n + i, n - i]
                    )
                    powers.append(
                        abs(np.array(slab(1 + (layers - 1) / neff**2, 0.005, f * neff)))
                        ** 2
                    )
        a = np.array(powers)
        return {"R": float(a[:, 0].max()), "T": float(a[:, 1].min())}

    problem = d.Problem(
        "width-v1",
        [3.0, 2.0, 20],
        measure,
        [d.Goal("R"), d.Goal("T", True)],
        bounds=([1.5, 1.5, 15], [4, 4, 40]),
        limits=[d.Limit("R", 0.05), d.Limit("T", 0.85, lower=True)],
    )
    history = d.optimize(problem, "ga", 24, step=0.2)
    return min(history, key=d.rank)


def check(candidate=None):
    x = (
        candidate
        if candidate is not None
        else runpy.run_path(str(Path(__file__).with_name("check_robust.py")))[
            "experiment"
        ](True)["best"]["x"]
    )
    results = []
    dx = 0.005
    for width in [0.8, 1.2] if candidate is None else [0.9, 1.1]:
        ny = round(width / dx) - 1
        grid = FDFDGrid2D(680, ny, dx, npml_x=160, npml_y=0)
        lead = np.ones(ny)
        for f in [0.925, 1.075]:
            neff, mode = solve_tmz_slab_mode(lead, dx, f)
            src = np.zeros((680, ny), complex)
            src[185] = mode
            for i in [-1, 0, 1]:
                n = round(x[2])
                layers = np.repeat(
                    [debye(f, v, 0.175, 0.1) for v in x[:2]], [n + i, n - i]
                )
                eps = np.ones_like(src)
                eps[300 : 300 + len(layers)] = layers[:, None]
                field = solve_tmz_fdfd(grid, f, eps, src)
                r, t = scattering(
                    *(port(field, lead, f, dx, j, 35) for j in [220, 405])
                )
                ref = slab(1 + (layers - 1) / neff**2, dx, f * neff)
                powers = abs(np.array([r, t])) ** 2
                error = abs(powers - abs(np.array(ref)) ** 2).max()
                results.append([width, f, i, *powers, error])
    return results


if __name__ == "__main__":
    import sys

    if "--joint" in sys.argv:
        best = joint()
        rows = check(best["x"])
        print(json.dumps({"train": best, "rows": rows}, indent=2))
    else:
        rows = check()
        print(json.dumps(rows, indent=2))
    assert max(row[-1] for row in rows) < 0.001
