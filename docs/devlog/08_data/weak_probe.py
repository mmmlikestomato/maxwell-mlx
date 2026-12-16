"""Reproduce the weak-mode noise stress test in Devlogs 07 and 08."""
import json

import numpy as np

from maxwell_mlx.extrap import extrapolate_dft_vjp


def error(n, noise, seed):
    dt = 0.05
    t = np.arange(n) * dt
    decay, phase, amplitude = 0.01, 0.21, 0.001
    w = 2 * np.pi * 0.8
    strong = np.cos(2 * np.pi * 0.65 * t) * np.exp(-0.05 * t)
    y = strong + amplitude * np.cos(w * t + phase) * np.exp(-decay * t)
    y += noise * np.random.default_rng(seed).standard_normal(n)
    # Only the weak pole moves. The noise realization and DFT frequency are fixed.
    dy = -amplitude * t * np.sin(w * t + phase) * np.exp(-decay * t)

    def series(v):
        z = np.exp((-decay + 1j * v) * dt)
        return z / (1 - z) ** 2

    signed = np.exp(1j * phase) * series(0) - np.exp(-1j * phase) * series(-2 * w)
    exact = (0.5j * amplitude * dt**2 * signed).imag
    fit, grad = extrapolate_dft_vjp(
        y, dt, np.array([0.8]), np.array([1j]),
        window_start_frac=0.35, decimate=2, max_poles=4, sv_tol=1e-5,
    )
    return dict(relative=float(abs(grad @ dy / exact - 1)), rank=fit.retained_rank,
                used_extrapolation=fit.used_extrapolation, seed=seed)


if __name__ == "__main__":
    for length in (400, 800):
        for sigma in (0.0, 1e-5, 1e-4):
            rows = [error(length, sigma, i) for i in range(8 if sigma else 1)]
            print(json.dumps(dict(n=length, noise=sigma, trials=rows), allow_nan=False))
