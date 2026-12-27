"""Joint material and integer thickness design with fixed center after fabrication."""

import numpy as np
from gap_match import grid
from match import powers
from scipy.optimize import differential_evolution


def evaluate(x, conditions):
    a, b, c, m, h = x
    return powers([a, b, 39, m, 8], conditions, compensation="outer", cap=(c, h))


def search():
    full = grid()
    active = np.empty((6, 0))
    x = [2.5223225066054145, 4, 2.5223225066054145, 17, 8]
    best = np.inf
    for k in range(10):
        r, t = evaluate(x, full)
        value = max(r.max() - 0.05, 0.85 - t.min())
        if value < best:
            best = value
            candidate = x
        print(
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
            m, h = y[-2:]
            if m - h < 3:
                return 1.0
            u, v = evaluate(y, conditions)
            return max(u.max() - 0.05, 0.85 - v.min())

        result = differential_evolution(
            objective,
            [(1.5, 4)] * 3 + [(4, 30), (1, 27)],
            integrality=[False, False, False, True, True],
            x0=x,
            seed=38 + k,
            popsize=10,
            maxiter=90,
            tol=1e-7,
        )
        a, b, c, m, h = result.x.tolist()
        x = [a, b, c, int(m), int(h)]
    print("best", candidate, best)


if __name__ == "__main__":
    search()
    # Use the same dielectric for the caps and center.
    r, t = evaluate([1.543, 4, 4, 15, 6], grid())
    print("rounded", r.max(), t.min(), np.sum((r <= 0.05) & (t >= 0.85)))
