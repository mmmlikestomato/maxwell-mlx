"""2-D TMz EMC benchmark. Unit length 10 mm, c=1, exp(+i omega t)."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import spsolve

from maxwell_mlx.pngf.fdfd2d import FDFDGrid2D, build_tmz_system_matrix

FREQ = (0.2, 0.25, 0.3)
CAND = ((1, 0), (2, 0.6), (2, 1.2), (4, 0.3), (4, 0.5))


def geometry(p, design):
    a = np.arange(-4 * p, 4 * p + 1)
    x, y = a[:, None], a[None, :]
    if design is None:
        return np.zeros((len(a), len(a)), bool)
    n, pitch = design
    pec = ((abs(x) == p) & (abs(y) <= 0.7 * p)) | (
        (abs(y) == round(0.7 * p)) & (abs(x) <= p)
    )
    for c in (np.arange(n) - (n - 1) / 2) * pitch:
        pec &= ~((y == round(0.7 * p)) & (abs(x - round(c * p)) < round(0.4 * p / n)))
    return pec


def solve(p, f, design, positions=(0,), weights=(1,)):
    mask = geometry(p, design)
    n = len(mask)
    pad = round(1.5 * p)
    grid = FDFDGrid2D(n, n, 1 / p, npml_x=pad, npml_y=pad)
    matrix = build_tmz_system_matrix(grid, f, np.ones_like(mask, float))
    rhs = np.zeros(mask.shape, complex)
    rhs[4 * p + np.rint(np.array(positions) * p).astype(int), 4 * p] = (
        np.array(weights) * p**2
    )
    keep = ~mask.ravel()
    field = np.zeros(n * n, complex)
    sub = matrix[keep, :][:, keep]
    field[keep] = spsolve(sub, rhs.ravel()[keep])
    assert abs(sub @ field[keep] - rhs.ravel()[keep]).max() < 1e-7
    return field.reshape(mask.shape)


def probes(e, p):
    x = np.arange(len(e)) - 4 * p
    ring = np.maximum(abs(x[:, None]), abs(x[None, :])) == round(1.5 * p)
    return np.sqrt(np.mean(abs(e[ring]) ** 2))


def shield(out):
    rows = []
    best = CAND[0]
    for p in (20, 40):
        designs = CAND if p == 20 else (CAND[0], best)
        for f in FREQ:
            free = solve(p, f, None)
            np.save(out / f"free-{p}-{f}.npy", free)
            if f == 0.25:
                closed = solve(p, f, (0, 0))
                assert probes(closed, p) < 1e-12
            for d in designs:
                field = solve(p, f, d)
                np.save(out / f"field-{p}-{f}-{d[0]}-{d[1]}.npy", field)
                se = 20 * np.log10(probes(free, p) / probes(field, p))
                rows.append([p, f, d, se])
                print(rows[-1], flush=True)
        if p == 20:
            best = max(CAND, key=lambda d: min(r[-1] for r in rows if r[2] == d))
    (out / "shield.json").write_text(json.dumps(rows, indent=2))


def extra(out):
    rows = json.loads((out / "shield.json").read_text())
    best = tuple(rows[-1][2])
    ref = probes(solve(80, 0.25, None), 80)
    result = []
    for d in (CAND[0], best):
        se = 20 * np.log10(ref / probes(solve(80, 0.25, d), 80))
        result.append([80, 0.25, d, se])
        print(result[-1], flush=True)
    (out / "extra.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    (extra if "--extra" in sys.argv else shield)(Path(sys.argv[1]))
