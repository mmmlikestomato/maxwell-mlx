"""Projected three-state design. Run with a fresh output directory."""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from diagnose import base, reference
from fabrication import assess
from scipy.ndimage import gaussian_filter


def project(s, beta, eta):
    z = np.tanh(beta * (s - eta))
    d = np.tanh(beta * eta) + np.tanh(beta * (1 - eta))
    return (np.tanh(beta * eta) + z) / d, beta * (1 - z * z) / d


def metrics(t):
    return t.diagonal(axis1=1, axis2=2).min(axis=1), t[:, ~np.eye(4, dtype=bool)].max(
        axis=1
    )


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    mx.set_default_device(mx.gpu)
    steps = 2000
    ref = reference(steps)
    weights = np.where(np.eye(4), 1.0, 6.0).ravel() / 4
    engine, eps, ds = base["adj"](1, ref, port_weights=weights)
    rho = np.full((150, 150), 0.5)
    m = v = 0.0
    for i in range(16):
        beta = 2 ** (i // 4 + 1)
        smooth = gaussian_filter(rho, 1.5)
        gradients = []
        powers = []
        for eta in (0.5, 0.6, 0.4):
            x, d = project(smooth, beta, eta)
            eps[ds] = 1 + 7 * x
            r = engine.value_and_grad(eps, steps)
            gradients.append(7 * d * r.grad_eps_design)
            powers.append(r.transmissions.reshape(4, 4).copy())
        t = np.stack(powers)
        low, high = metrics(t)
        gap = np.maximum(0.85 - low, high - 0.01)
        w = np.exp(8 * (gap - gap.max()))
        g = gaussian_filter(np.average(gradients, axis=0, weights=w), 1.5)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        step = (
            0.04 * np.sqrt(1 - 0.999 ** (i + 1)) / (1 - 0.9 ** (i + 1)) / np.sqrt(beta)
        )
        np.savez(out / f"step{i}.npz", rho=rho, t=t, beta=beta)
        rho = np.clip(rho + step * m / (np.sqrt(v) + 1e-9), 0, 1)
        print(i, low, high, flush=True)
    np.save(out / "rho.npy", rho)
    mask = gaussian_filter(rho, 1.5) >= 0.5
    n = 16000
    loss, t = assess(mask, n, reference(n))
    np.savez(out / "binary.npz", mask=mask, t=t)
    print("binary", loss, *metrics(t), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
