"""Frequency exchange across M40 manufacturing scenarios."""

import numpy as np
from interface_match import interface_grid
from material_match import fields
from scipy.optimize import minimize_scalar

from maxwell_mlx.robust import exchange, refine_peaks


def scenarios():
    grid = interface_grid()
    base = grid[:, grid[1] == grid[1].min()]
    factors = np.indices((3, 3)).reshape(2, -1) * 0.01 + 0.99
    return np.vstack((np.tile(base, 9), np.repeat(factors, base.shape[1], axis=1)))


def separate(x):
    base = scenarios()
    axis = np.linspace(0.9, 1.1, 41)

    def residual(rows, f):
        c = base[:, rows].copy()
        c[1] = f
        r, t = fields(x, c)
        return r - 0.05, 0.85 - t

    n = base.shape[1]
    rows = np.arange(n)
    samples = np.stack([residual(rows, f) for f in axis], axis=-1)
    witnesses = []
    worst = []
    for j in range(2):
        v, i, f = refine_peaks(samples[j], axis, n, lambda r, z, j=j: residual(r, z)[j])
        point = base[:, i].copy()
        point[1] = f
        witnesses.append(point)
        worst.append(v)
    return np.array(worst), np.column_stack(witnesses)


def solve(x, c):
    def objective(a):
        r, t = fields([a, *x[1:]], c)
        return max(r.max() - 0.05, 0.85 - t.min())

    x[0] = minimize_scalar(
        objective, bounds=(1.6, 1.8), method="bounded", options={"xatol": 1e-10}
    ).x
    return x


if __name__ == "__main__":
    best, hist = exchange(
        [1.703350981867873, 3.9999988961246578, 15, 6], separate, solve, rounds=4
    )
    for x, w, p in hist:
        print(x.tolist(), w[0] + 0.05, 0.85 - w[1], p[1].tolist())
    print("best", best.tolist())
