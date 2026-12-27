"""Fixed 78-cell stack. Compare two correlated thickness error models."""

import numpy as np
from gap_match import grid
from match import powers
from scipy.optimize import minimize_scalar

previous = [2.602662387144934, 3.9999991987183527, 39, 13, 8]


def search(mode):
    full = grid()

    def score(x, conditions):
        r, t = powers(x, conditions, compensation=mode)
        return max(r.max() - 0.05, 0.85 - t.min()), r, t

    x = previous
    best = np.inf
    active = np.empty((6, 0))
    for k in range(10):
        loss, r, t = score(x, full)
        if loss < best:
            best = loss
            candidate = x
        print(
            mode,
            k,
            x,
            r.max(),
            t.min(),
            np.sum((r <= 0.05) & (t >= 0.85)),
            full[:, r.argmax()],
            full[:, t.argmin()],
        )
        new = np.unique(
            np.column_stack((active, full[:, [r.argmax(), t.argmin()]])), axis=1
        )
        if new.shape == active.shape:
            break
        active = new
        options = []
        for m in range(3, 30):

            def objective(e, m=m, conditions=active):
                return score([e, 4, 39, m, 8], conditions)[0]

            opt = minimize_scalar(objective, bounds=(1.5, 4), method="bounded")
            options.append((opt.fun, [float(opt.x), 4, 39, m, 8]))
        x = min(options)[1]
    print("best", mode, candidate, best)


if __name__ == "__main__":
    for model in ("center", "outer"):
        search(model)
