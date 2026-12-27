"""Exchange worst cases across batches of correlated material errors."""

from itertools import product

import numpy as np
from interface_match import interface_grid
from scipy.optimize import differential_evolution
from split_match import evaluate


def fields(x, c):
    a, b, m, h = x
    high = b * c[9]
    return evaluate([a * c[8], high, high, m, h], c[:8])


def scan(x, base):
    worst = np.full(2, -np.inf)
    points = np.empty((10, 2))
    failed = 0
    for pair in product((0.99, 1.0, 1.01), repeat=2):
        c = np.vstack(
            (base, np.broadcast_to(np.array(pair)[:, None], (2, base.shape[1])))
        )
        r, t = fields(x, c)
        failed += np.count_nonzero((r > 0.05) | (t < 0.85))
        for j, v in enumerate((r - 0.05, 0.85 - t)):
            i = v.argmax()
            if v[i] > worst[j]:
                worst[j] = v[i]
                points[:, j] = c[:, i]
    return worst, points, failed


def search():
    base = interface_grid()
    active = np.empty((10, 0))
    x = [1.6864592521951602, 4.0, 15, 6]
    best = np.inf
    for k in range(10):
        w, points, failed = scan(x, base)
        print(k, x, w[0] + 0.05, 0.85 - w[1], failed, points.T.tolist(), flush=True)
        if max(w) < best:
            best = max(w)
            candidate = x
        new = np.unique(np.column_stack((active, points)), axis=1)
        if new.shape == active.shape:
            break
        active = new

        def loss(y, c=active):
            if y[2] - y[3] < 4:
                return 1.0
            r, t = fields(y, c)
            return max(r.max() - 0.05, 0.85 - t.min())

        x = differential_evolution(
            loss,
            [(1.5, 4)] * 2 + [(6, 30), (2, 26)],
            integrality=[False, False, True, True],
            seed=40 + k,
            x0=x,
            maxiter=100,
            tol=1e-7,
        ).x.tolist()
    print("best", candidate, best, "active", active.shape[1])


if __name__ == "__main__":
    search()
