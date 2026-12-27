"""Two physical outputs and matched one-cell etch operators."""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from diagnose import base, reference
from projected import project
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter

W = np.array([1.50, 1.55])


def etch(x, state):
    if state == 0:
        return x, lambda g: g
    a, b = x.shape
    offsets = [(1, 1), (0, 1), (2, 1), (1, 0), (1, 2)]
    padded = np.pad(x, 1)
    patches = np.stack([padded[i : i + a, j : j + b] for i, j in offsets])
    y = (patches.min if state < 0 else patches.max)(axis=0)
    ties = patches == y

    def backward(g):
        v = np.zeros_like(padded, dtype=float)
        for (i, j), part in zip(offsets, ties * (g / ties.sum(axis=0)), strict=True):
            v[i : i + a, j : j + b] += part
        return v[1:-1, 1:-1]

    return y, backward


def model(n):
    grid, eps, ds, src, ports = base["setup"]()
    for p in ports[::3]:
        eps[331:, p - 3 : p + 3] = 1
    ref = reference(n, W)
    weights = np.zeros((4, 184))
    for i, w in enumerate(W):
        for j, p in enumerate(ports[1:3]):
            weights[2 * i + j, p - 130 : p - 70] = base["mode"](0.04, w)[1]
    obj = base["ModeOverlapObjective"](
        345,
        slice(100, 284),
        np.repeat(1 / W, 2),
        weights,
        freq_weights=np.array([1.0, 6.0, 6.0, 1.0]) / 2,
        norm_powers=np.repeat(abs(ref[:, 1]) ** 2, 2),
        target_transmissions=np.eye(2).ravel(),
    )
    engine = base["ReverseAdjointFDTD2D"](grid, ds, src, obj)

    def evaluate(x, grad=False):
        eps[ds] = 1 + 7 * x
        if grad:
            res = engine.value_and_grad(eps, n)
            return res.transmissions.reshape(2, 2), 7 * res.grad_eps_design
        mon = base["LineDFTMonitor2D"]
        r = base["FDTD2D"](grid, eps_r=eps, compiled=True).run(
            n,
            src,
            dft_monitors=[
                mon(key, i, slice(100, 284), 1 / W)
                for key, i in (("in", 167), ("out", 345))
            ],
        )
        return abs(base["project"](r, waves=W)[:, 3:5] / ref[:, 1, None]) ** 2

    return evaluate


def violation(t):
    return np.maximum(
        0.85 - t.diagonal(axis1=1, axis2=2).min(1), t[:, [0, 1], [1, 0]].max(1) - 0.01
    )


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    mx.set_default_device(mx.gpu)
    rho = np.full((150, 150), 0.5)
    test = np.random.default_rng(47).random(rho.shape) > 0.5
    for s, f in ((-1, binary_erosion), (1, binary_dilation)):
        np.testing.assert_array_equal(etch(test, s)[0], f(test))
    print("etch ok", flush=True)
    evaluate = model(2000)
    m = v = 0.0
    beta = 2.0
    best = np.inf
    states = (0, -1, 1)
    for k in range(12):
        smooth = gaussian_filter(rho, 1.5)
        x, d = project(smooth, beta, 0.5)
        ts = []
        gs = []
        for s in states:
            y, back = etch(x, s)
            t, g = evaluate(y, True)
            ts.append(t)
            gs.append(back(g))
        t = np.stack(ts)
        gap = violation(t)
        grad = gaussian_filter(d * np.average(gs, axis=0, weights=np.exp(6 * gap)), 1.5)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        np.savez(out / f"step{k}.npz", rho=rho, beta=beta, t=t)
        if k in (3, 7, 11):
            mask = smooth >= 0.5
            binary = np.stack([evaluate(etch(mask, s)[0]) for s in states])
            score = violation(binary).max()
            print(k, beta, "binary", score, flush=True)
            np.savez(out / f"binary{k}.npz", mask=mask, t=binary)
            if score < best:
                best = score
                chosen = mask
            trial = project(smooth, beta * 2, 0.5)[0]
            alt = np.stack([evaluate(etch(trial, s)[0]) for s in states])
            print("fixed", gap.max(), violation(alt).max(), flush=True)
            if violation(alt).max() <= gap.max() + 0.01:
                beta *= 2
        rho = np.clip(
            rho
            + 0.025
            * np.sqrt(1 - 0.999 ** (k + 1))
            / (1 - 0.9 ** (k + 1))
            * m
            / (np.sqrt(v) + 1e-9),
            0,
            1,
        )
    final = model(16000)
    t = np.stack([final(etch(chosen, s)[0]) for s in states])
    np.savez(out / "final.npz", mask=chosen, t=t)
    print(t.tolist(), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
