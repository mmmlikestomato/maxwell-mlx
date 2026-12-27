"""Two-layer normal incidence design, with disjoint training and holdout."""

import json

import numpy as np

from maxwell_mlx import design as d
from maxwell_mlx.cell import debye, slab


def evaluate(x, frequencies, states):
    def run(state, fs):
        delta, bias = state
        n = round(x[2]) if len(x) == 3 else 20
        result = []
        for f in fs:
            layers = np.repeat(
                [debye(f, v, delta, 0.1) for v in x[:2]], [n + bias, n - bias]
            )
            r, t = slab(layers, 0.005, f)
            result.append([abs(r) ** 2, abs(t) ** 2])
        return np.array(result)

    return d.conditions(states, frequencies, run)["values"]


def summary(data):
    r, t = data[..., 0], data[..., 1]
    return {
        "reflection": float(r.max()),
        "transmission": float(t.min()),
        "feasible": float(((r <= 0.05) & (t >= 0.85)).mean()),
    }


def experiment(variable=False):
    train = {"a": (0.1, -1), "b": (0.1, 0), "c": (0.1, 1)}
    held = {str(i): (0.15, i) for i in [-1, 0, 1]}
    p = d.Problem(
        "slab-v1",
        [3.0, 2.0, 20] if variable else [3.0, 2.0],
        lambda x: summary(evaluate(x, [0.9, 1.1], train)),
        [d.Goal("reflection"), d.Goal("transmission", True)],
        bounds=([1.5, 1.5, 15], [4, 4, 40]) if variable else (1.5, 4.0),
        limits=[d.Limit("reflection", 0.05), d.Limit("transmission", 0.85, lower=True)],
    )
    hist = d.optimize(p, "ga", 24, step=0.2)
    best = min(hist, key=d.rank)
    values = evaluate(best["x"], [0.95, 1.05], held)
    return {
        "initial": hist[0],
        "best": best,
        "front": d.pareto(hist),
        "held": summary(values),
        "matrix": values.tolist(),
        "blind": summary(
            evaluate(
                best["x"], [0.925, 1.075], {str(i): (0.175, i) for i in [-1, 0, 1]}
            )
        )
        if variable
        else None,
    }


if __name__ == "__main__":
    print(json.dumps({"fixed": experiment(), "variable": experiment(True)}, indent=2))
