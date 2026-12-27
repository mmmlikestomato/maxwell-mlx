"""Derivative-free robust design. Constraint residuals must be <= 0."""

import numpy as np


def exchange(initial, separate, solve, *, rounds=8):
    """separate(x) returns residual vector and one witness column per constraint.
    solve(x, columns) proposes a candidate. Return best scanned design and history.
    Repeated witnesses indicate stagnation, not a feasibility certificate.
    """
    if rounds < 1:
        raise ValueError("positive rounds required")
    x = np.array(initial, dtype=float)
    active = None
    history = []
    best = np.inf
    for k in range(rounds):
        w, p = map(np.asarray, separate(x.copy()))
        if (
            w.ndim != 1
            or not w.size
            or p.ndim != 2
            or p.shape[1] != w.size
            or not np.isfinite(w).all()
            or not np.isfinite(p).all()
        ):
            raise ValueError("Expected finite residuals and matching witness columns")
        if w.max() < best:
            best = w.max()
            candidate = x.copy()
        new = np.unique(p if active is None else np.column_stack((active, p)), axis=1)
        history.append((x.copy(), w.copy(), p.copy()))
        if k + 1 == rounds or (active is not None and new.shape == active.shape):
            break
        active = new
        x = np.asarray(solve(x.copy(), active.copy()), dtype=float)
    return candidate, history


def refine_peaks(values, axis, rows, evaluate, *, iterations=18):
    """Maximize each sampled row, refining every resolved local peak in batches.
    evaluate(row_indices, coordinates) returns one value per pair. Endpoints included.
    """
    axis = np.asarray(axis, dtype=float)
    values = np.asarray(values, dtype=float)
    if (
        axis.ndim != 1
        or len(axis) < 3
        or not np.all(np.diff(axis) > 0)
        or values.shape != (rows, len(axis))
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected finite spectra on increasing axis")
    i, j = np.unravel_index(values.argmax(), values.shape)
    best = (values[i, j], i, axis[j])
    mid = values[:, 1:-1]
    r, c = np.where(
        (mid >= values[:, :-2])
        & (mid >= values[:, 2:])
        & ((mid > values[:, :-2]) | (mid > values[:, 2:]))
    )
    if not r.size:
        return best
    lo, hi = axis[c], axis[c + 2]
    for _ in range(iterations):
        a, b = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
        va, vb = evaluate(r, a), evaluate(r, b)
        for v, f in ((va, a), (vb, b)):
            if not np.isfinite(v).all():
                raise ValueError("nonfinite refinement")
            idx = v.argmax()
            if v[idx] > best[0]:
                best = v[idx], r[idx], f[idx]
        lo, hi = np.where(va < vb, a, lo), np.where(va < vb, hi, b)
    return best
