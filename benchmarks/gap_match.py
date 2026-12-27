"""Run as python benchmarks/gap_match.py. All samples are design data."""

import numpy as np
from match import powers
from scipy.optimize import differential_evolution

baseline = [2.59228965, 4, 39, 14, 8]


def grid():
    offsets = [-1, 0, 1]
    return np.array(
        np.meshgrid(
            [0.8, 0.9, 1.1, 1.2],
            np.linspace(0.9, 1.1, 41),
            [0.1, 0.175],
            offsets,
            offsets,
            offsets,
        )
    ).reshape(6, -1)


def search():
    full = grid()
    active = np.empty((6, 0))
    x = baseline
    for k in range(12):
        r, t = powers(x, full)
        print(
            k,
            list(map(float, x)),
            r.max(),
            t.min(),
            np.sum((r <= 0.05) & (t >= 0.85)),
            full[:, r.argmax()],
            full[:, t.argmin()],
            flush=True,
        )
        new = np.unique(
            np.column_stack((active, full[:, [r.argmax(), t.argmin()]])), axis=1
        )
        if new.shape == active.shape:
            break
        active = new

        def loss(y, active=active):
            if y[3] + y[4] >= y[2]:
                return 1.0
            a, b = powers(y, active)
            return max(a.max() - 0.05, 0.85 - b.min())

        x = differential_evolution(
            loss,
            [(1.5, 4)] * 2 + [(16, 39), (2, 36), (2, 8)],
            integrality=[False, False, True, True, True],
            seed=35 + k,
            x0=x,
            tol=1e-6,
            maxiter=90,
            popsize=9,
        ).x


if __name__ == "__main__":
    search()
