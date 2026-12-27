"""Independent time-marching cross-check for the two saved bends at 1550 nm."""

import json
import sys
from pathlib import Path

import numpy as np

from maxwell_mlx.studio.diagnostics import sites
from maxwell_mlx.studio.model import frames, material
from maxwell_mlx.studio.photonics import matrix, mode, variant


def measure(d):
    # Fit the last 1000 steps at each stop with both quadratures and DC.
    e = material(d)
    _, _, a, b = sites(d)
    dx = d["dx"]
    dt = dx * d["courant"] / np.sqrt(2)
    omega = 2 * np.pi / d["wavelength"]
    wl = np.pi * dt / np.sin(0.5 * omega * dt)
    p = d["pml"] + 1
    span = slice(p, -p)
    projections = []
    phases = []
    for i in (a, b):
        n, u = mode(e, d, i, wl, 0)
        projections.append(u[span])
        phases.append(2 * np.arcsin(np.pi * n * dx / wl))
    data = []
    result = []
    for step, field in frames(d | {"steps": 3000, "stride": 6}):
        data.append(
            [
                step,
                *[
                    float(field[j, span] @ u)
                    for i, u in zip((a, b), projections)
                    for j in (i, i + 1)
                ],
            ]
        )
        if step not in (1500, 3000):
            continue
        x = np.array(data[-166:])
        t = x[:, 0] * dt * omega
        basis = np.column_stack([np.cos(t), -np.sin(t), np.ones_like(t)])
        re, im, _ = np.linalg.lstsq(basis, x[:, 1:], rcond=None)[0]
        powers = []
        for (c, h), q in zip((re + 1j * im).reshape(2, 2), phases):
            forward = (c * np.exp(1j * q) - h) / (2j * np.sin(q))
            powers.append(float(np.sin(q) * abs(forward) ** 2))
        result.append({"steps": step, "T": powers[1] / powers[0]})
    return result


def main(folder):
    d = json.loads((folder / "original.mxsim").read_text())
    guide = variant(d, "width", 1.12)
    out = {}
    for m in (0, 1):
        n, _ = mode(material(guide), guide, 56, 1.55, m)
        phase = 2 * np.arcsin(np.pi * n * d["dx"] / 1.55) * (264 - 56)
        z = matrix(guide, 1.55, m, straight=True)
        target = np.exp(-1j * phase) * np.array([[0, 1], [1, 0]])
        out[f"M{m}_straight_error"] = float(abs(z - target).max())
    for name in ("original", "optimized"):
        out[name] = measure(json.loads((folder / f"{name}.mxsim").read_text()))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
