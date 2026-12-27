"""Unified Apple M3 forward throughput & memory scaling benchmark for CPC.

Compares on identical 2D TMz grids, time steps, and boundaries:
    - numpy_cpu    : pure NumPy float32 reference stepper (CPU)
    - mlx_cpu      : maxwell-mlx compiled MLX stepper (CPU)
    - mlx_metal    : maxwell-mlx compiled MLX stepper (Metal GPU)
    - metal_tiled  : maxwell-mlx custom Metal TilePlan kernel (Metal GPU)
    - jax_cpu      : JAX jit + lax.scan float32 stepper (CPU, run in ext-venv)

Each backend runs in its own isolated subprocess to keep RSS measurements clean.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np


def _make_wave(n_steps: int, dx: float) -> tuple[float, np.ndarray]:
    dt = float(0.95 * dx / math.sqrt(2.0))
    t = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt
    f0 = 0.045 / dx
    width = min(n_steps * dt / 10.0, 1.0 / f0)
    v = t - 4.0 * width
    wave = (np.cos(2.0 * math.pi * f0 * v) * np.exp(-0.5 * (v / width) ** 2)).astype(np.float32)
    return dt, wave


def _measure(fn, n_warm: int = 1, n_runs: int = 5, mx=None) -> dict:
    cold_s = None
    warm_s: list[float] = []
    peaks: list[float] = []
    for i in range(n_warm + n_runs):
        if mx is not None:
            mx.reset_peak_memory()
        t0 = time.perf_counter()
        out = fn()
        elapsed = time.perf_counter() - t0
        if i == 0:
            cold_s = elapsed
        else:
            warm_s.append(elapsed)
        if mx is not None:
            peaks.append(mx.get_peak_memory() / 2**20)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return {
        "cold_s": float(cold_s),
        "warm_s": [float(x) for x in warm_s],
        "median_s": float(np.median(warm_s)),
        "rss_mib": float(rss),
        "mlx_peak_mib": float(max(peaks)) if peaks else None,
        "ez_norm": float(np.linalg.norm(out[0])),
    }


def run_numpy(nx: int, ny: int, n_steps: int, npml: int) -> dict:
    if npml != 0:
        raise ValueError("numpy_cpu baseline supports PEC (npml=0) only")
    dx = 1.0
    dt, wave = _make_wave(n_steps, dx)
    dt32 = np.float32(dt)
    px, py = nx // 2, ny // 2

    def bench():
        ez = np.zeros((nx, ny), dtype=np.float32)
        hx = np.zeros((nx, ny - 1), dtype=np.float32)
        hy = np.zeros((nx - 1, ny), dtype=np.float32)
        for n in range(n_steps):
            hx -= dt32 * (ez[:, 1:] - ez[:, :-1])
            hy += dt32 * (ez[1:, :] - ez[:-1, :])
            curl = (hy[1:, 1:-1] - hy[:-1, 1:-1]) - (hx[1:-1, 1:] - hx[1:-1, :-1])
            ez[1:-1, 1:-1] += dt32 * curl
            ez[px, py] -= dt32 * wave[n]
        return ez, hx, hy

    return _measure(bench, n_warm=1, n_runs=3)


def run_jax(nx: int, ny: int, n_steps: int, npml: int) -> dict:
    if npml != 0:
        raise ValueError("jax_cpu baseline supports PEC (npml=0) only")
    import jax
    import jax.numpy as jnp

    assert jax.default_backend() == "cpu"
    dx = 1.0
    dt, wave = _make_wave(n_steps, dx)
    dt32 = np.float32(dt)
    px, py = nx // 2, ny // 2
    wave_j = jnp.asarray(wave)

    def step(state, val):
        ez, hx, hy = state
        hx = hx - dt32 * jnp.diff(ez, axis=1)
        hy = hy + dt32 * jnp.diff(ez, axis=0)
        curl = jnp.diff(hy, axis=0)[:, 1:-1] - jnp.diff(hx, axis=1)[1:-1, :]
        ez = jnp.pad(ez[1:-1, 1:-1] + dt32 * curl, 1).at[px, py].add(-dt32 * val)
        return (ez, hx, hy), None

    @jax.jit
    def solve(w):
        init = (
            jnp.zeros((nx, ny), dtype=jnp.float32),
            jnp.zeros((nx, ny - 1), dtype=jnp.float32),
            jnp.zeros((nx - 1, ny), dtype=jnp.float32),
        )
        return jax.lax.scan(step, init, w)[0]

    def bench():
        ez, hx, hy = jax.block_until_ready(solve(wave_j))
        return np.asarray(ez), np.asarray(hx), np.asarray(hy)

    return _measure(bench, n_warm=1, n_runs=5)


def run_mlx(engine: str, nx: int, ny: int, n_steps: int, npml: int) -> dict:
    import mlx.core as mx

    from maxwell_mlx.core import PointSource2D, YeeGrid2D
    from maxwell_mlx.fdtd import FDTD2D

    if engine == "mlx_cpu":
        mx.set_default_device(mx.cpu)
    else:
        mx.set_default_device(mx.gpu)

    dx = 1.0
    _, wave = _make_wave(n_steps, dx)
    grid = YeeGrid2D(nx, ny, dx, courant=0.95, npml_x=npml, npml_y=npml)
    sim = FDTD2D(grid, eps_r=1.0, source_mode="current")
    px, py = nx // 2, ny // 2

    class _Wave:
        def sample(self, times):
            return wave

    if engine == "metal_tiled":
        from maxwell_mlx.fdtd.tiled import TilePlan

        plan = TilePlan(sim, (px, py))
        # TilePlan accepts the pre-scaled Ez increment (-dt/eps_r * J_z)
        drive = mx.array((-np.float32(grid.dt) * wave)[:, None])

        def bench():
            ez, hx, hy = plan(drive)
            mx.eval(ez, hx, hy)
            return np.asarray(ez[0]), np.asarray(hx[0]), np.asarray(hy[0])
    else:
        src = PointSource2D(px, py, _Wave())

        def bench():
            res = sim.run(n_steps, [src])
            return res.final_fields["Ez"], res.final_fields["Hx"], res.final_fields["Hy"]

    return _measure(bench, n_warm=1, n_runs=5, mx=mx)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "engine", choices=["numpy_cpu", "mlx_cpu", "mlx_metal", "metal_tiled", "jax_cpu"]
    )
    parser.add_argument("--nx", type=int, required=True)
    parser.add_argument("--ny", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--npml", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.engine == "numpy_cpu":
        rec = run_numpy(args.nx, args.ny, args.steps, args.npml)
    elif args.engine == "jax_cpu":
        rec = run_jax(args.nx, args.ny, args.steps, args.npml)
    else:
        rec = run_mlx(args.engine, args.nx, args.ny, args.steps, args.npml)

    rec.update(
        engine=args.engine,
        nx=args.nx,
        ny=args.ny,
        steps=args.steps,
        npml=args.npml,
        mcells_per_s=float(args.nx * args.ny * args.steps / rec["median_s"] / 1e6),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2, allow_nan=False))
    print(
        f"{args.engine:12s} {args.nx}x{args.ny} n={args.steps} npml={args.npml:2d} | "
        f"{rec['median_s']*1e3:8.2f} ms | {rec['mcells_per_s']:7.1f} Mcells/s | "
        f"RSS={rec['rss_mib']:6.1f} MiB | MLX={rec['mlx_peak_mib']}"
    )


if __name__ == "__main__":
    main()
