"""Independent float64 centered directional derivatives for the PEC benchmark."""

import json
import sys
from pathlib import Path

import numpy as np


def objective(eps, n):
    t = np.arange(n)
    wave = np.sin(0.23 * t) * np.exp(-(((t - 40) / 18) ** 2))
    e = np.zeros_like(eps)
    x = e[:, :-1].copy()
    y = e[:-1].copy()
    for v in wave:
        x -= 0.65 * np.diff(e, axis=1)
        y += 0.65 * np.diff(e, axis=0)
        e[1:-1, 1:-1] += (
            0.65
            / eps[1:-1, 1:-1]
            * (np.diff(y, axis=0)[:, 1:-1] - np.diff(x, axis=1)[1:-1])
        )
        e[64, 48] += v
    return (e * e).sum()


def check(src, suffix=""):
    h = 0.0001
    rows = []
    for n in (256, 1024):
        grad = np.load(src / f"grad-{n}-32{suffix}.npz")["arr_1"]
        direction = np.random.default_rng(42).standard_normal(grad.shape)
        exact = (
            objective(1.5 + h * direction, n) - objective(1.5 - h * direction, n)
        ) / (2 * h)
        derivative = (grad * direction).sum()
        rows.append([n, exact, derivative, abs(derivative / exact - 1)])
    print(json.dumps(rows, indent=2))
    assert max(r[-1] for r in rows) < 0.02


if __name__ == "__main__":
    check(Path(sys.argv[1]), "metal" if "--metal" in sys.argv else "")
