"""Joint material and integer thickness design with fixed center after fabrication."""

import numpy as np
from gap_match import grid
from match import powers
from scipy.optimize import differential_evolution


def search(limit):
    full = grid()
    active = np.empty((6, 0))
    x = [2.5223225066054145, 4, 39, 17, 8]
    best = np.inf
    for k in range(10):
        r, t = powers(x, full, compensation="outer")
        value = max(r.max() - 0.05, 0.85 - t.min())
        if value < best:
            best = value
            candidate = x
        print(
            limit,
            k,
            x,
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

        def objective(y, conditions=active):
            a, b, m, g = y
            if m + g >= 39:
                return 1.0
            u, v = powers([a, b, 39, m, g], conditions, compensation="outer")
            return max(u.max() - 0.05, 0.85 - v.min())

        result = differential_evolution(
            objective,
            [(1.5, 4)] * 2 + [(3, 36), (2, limit)],
            integrality=[False, False, True, True],
            x0=x[:2] + x[3:],
            seed=37 + k,
            popsize=10,
            maxiter=90,
            tol=1e-7,
        )
        a, b, m, g = result.x.tolist()
        x = [a, b, 39, int(m), int(g)]
    print("best", limit, candidate, best)


if __name__ == "__main__":
    for limit in range(8, 13):
        search(limit)
