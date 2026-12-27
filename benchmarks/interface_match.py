"""Joint material and integer thickness design with fixed center after fabrication."""

import numpy as np
from gap_match import grid
from scipy.optimize import differential_evolution
from split_match import evaluate


def interface_grid():
    base = grid()
    offsets = np.indices((3, 3)).reshape(2, -1) - 1
    return np.vstack((np.tile(base, 9), np.repeat(offsets, base.shape[1], axis=1)))


def search(shared=False):
    full = interface_grid()
    active = np.empty((8, 0))
    x = [1.543, 4, 4, 15, 6]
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
            if m - h < 4:
                return 1.0
            if shared:
                y = [y[0], y[1], y[1], *y[2:]]
            u, v = evaluate(y, conditions)
            return max(u.max() - 0.05, 0.85 - v.min())

        result = differential_evolution(
            objective,
            [(1.5, 4)] * (2 if shared else 3) + [(6, 30), (2, 26)],
            integrality=[False] * (2 if shared else 3) + [True, True],
            x0=x[:2] + x[3:] if shared else x,
            seed=39 + k,
            popsize=10,
            maxiter=90,
            tol=1e-7,
        )
        values = result.x.tolist()
        if shared:
            values.insert(2, values[1])
        a, b, c, m, h = values
        x = [a, b, c, int(m), int(h)]
    print("best", candidate, best)


if __name__ == "__main__":
    search()
    search(shared=True)
