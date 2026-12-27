"""Numerical magnetic scans and continuous 2-D Green inversion."""

import json
import sys
from pathlib import Path

import numpy as np
from emc import FREQ, solve
from scipy.optimize import linear_sum_assignment
from scipy.special import hankel2

X = np.arange(-30, 31) / 20
S = np.arange(-10, 11) / 10
TRUE = np.array([-0.6, 0.1, 0.7])
WEIGHTS = np.array([1, 0.85 * np.exp(1.3j), 0.75 * np.exp(-0.9j)])


def kernel(x, h, f, s):
    k = 2 * np.pi * f
    r = np.hypot(x[:, None] - s, h)
    return -0.25j * hankel2(0, k * r), -0.25 * h / r * hankel2(1, k * r)


def scan(e, p, h, f):
    i = 4 * p + np.rint(p * X).astype(int)
    j = 4 * p + round(p * h)
    return e[i, j], 1j * (e[i, j + 1] - e[i, j - 1]) * p / (4 * np.pi * f)


def error(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def omp(a, b, count):
    cols = []
    residual = b
    result = np.zeros(a.shape[1], complex)
    for _ in range(count):
        score = abs(a.conj().T @ residual) / np.linalg.norm(a, axis=0)
        score[cols] = -1
        cols.append(int(score.argmax()))
        result[cols] = np.linalg.lstsq(a[:, cols], b, rcond=None)[0]
        residual = b - a @ result
    return result, cols


def invert(a, b, kind):
    ah = a.conj().T
    op = np.linalg.solve(
        ah @ a + (0.015 * np.linalg.norm(a, 2)) ** 2 * np.eye(len(ah)), ah
    )
    if kind == "complex":
        return op @ b
    if kind == "amplitude":
        z = abs(b)
        for _ in range(60):
            z = abs(b) * np.exp(1j * np.angle(a @ (op @ z)))
        return op @ z
    if kind == "phase":
        return op @ np.exp(1j * np.angle(b))
    raise ValueError(kind)


def run(out):
    rng = np.random.default_rng(20261218)
    rows = []
    for f in FREQ:
        p = 40
        field = solve(p, f, None, TRUE, WEIGHTS)
        heights = (0.25, 0.45, 0.8)
        scans = np.stack([scan(field, p, h, f)[1] for h in heights])
        a1, a2, c = [kernel(X, h, f, S)[1] for h in heights]
        a = np.vstack((a1, a2))
        b = scans[:2].ravel()
        test = scans[-1]
        free = np.load(out / f"free-{p}-{f}.npy")
        ref = kernel(X, 0.8, f, np.array([0]))[0][:, 0]
        green = error(scan(free, p, 0.8, f)[0], ref)
        sparse, cols = omp(a, b, 3)
        idx, j = linear_sum_assignment(abs(S[cols, None] - TRUE))
        location = abs(S[np.array(cols)[idx]] - TRUE[j]).max() / 0.1
        solution = invert(a, b, "complex")
        np.savez(
            out / f"scan-{f}.npz",
            scans=scans,
            recovered=solution,
            sparse=sparse,
            predicted=c @ solution,
            x=X,
            s=S,
            truth=TRUE,
            weights=WEIGHTS,
            heights=heights,
        )
        noise = []
        for snr in (None, 40, 30, 20, 10, 0):
            trials = []
            for _ in range(20 if snr is not None else 1):
                z = rng.normal(size=len(b)) + 1j * rng.normal(size=len(b))
                v = (
                    b
                    if snr is None
                    else b
                    + z / np.linalg.norm(z) * np.linalg.norm(b) * 10 ** (-snr / 20)
                )
                trial = []
                for kind in ("complex", "amplitude", "phase"):
                    estimate = invert(a, v, kind)
                    pred = c @ estimate
                    if kind == "amplitude":
                        pred = abs(pred)
                    if kind == "phase":
                        pred = pred / np.maximum(abs(pred), 1e-14)
                    reference = {
                        "complex": test,
                        "amplitude": abs(test),
                        "phase": test / abs(test),
                    }[kind]
                    trial.append(error(pred, reference))
                trials.append(trial)
            noise.append([snr, trials])
        print(f, green, location, S[cols], noise[0], flush=True)
        rows.append(
            {
                "f": f,
                "green": green,
                "location": location,
                "positions": S[cols].tolist(),
                "sparse_error": error(c @ sparse, test),
                "noise": noise,
            }
        )
    (out / "inverse.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
