"""CPML modal gradients with an independent float64 NumPy directional check."""

import json
import resource
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from maxwell_mlx.core import GaussianPulse, PointSource2D, YeeGrid2D
from maxwell_mlx.core.cpml import _cpml_arrays
from maxwell_mlx.fdtd import ModeOverlapObjective, ReverseAdjointFDTD2D


def setup(engine):
    grid = YeeGrid2D(128, 96, 0.05, 0.06, npml_x=12, npml_y=10)
    box = (slice(44, 76), slice(32, 64))
    eps = np.ones((128, 96))
    eps[box] = np.random.default_rng(42).uniform(1.5, 3, (32, 32))
    src = PointSource2D(28, 48, GaussianPulse(0.8, 0.5))
    obj = ModeOverlapObjective(
        88,
        slice(36, 60),
        np.array([0.7, 0.85]),
        np.exp(1j * np.linspace(-0.4, 0.7, 24)),
        freq_weights=np.array([0.4, 0.6]),
    )
    return ReverseAdjointFDTD2D(
        grid, box, [src], obj, engine=engine, checkpoint_every=128
    ), eps


def reference(sim, eps, n):
    g = sim.grid
    c = _cpml_arrays(g)
    src = sim.sources[0]
    o = sim.objective
    wave = src.waveform.sample((np.arange(n) + 0.5) * g.dt)
    e = np.zeros_like(eps)
    u = e[:, :-1].copy()
    v = e[:-1].copy()
    pu, pv = u.copy(), v.copy()
    px = np.zeros_like(e[1:-1, 1:-1])
    py = px.copy()
    trace = []
    for val in wave:
        a = np.diff(e, axis=1) / g.dy
        b = np.diff(e, axis=0) / g.dx
        pu = c["b_hy"] * pu + c["a_hy"] * a
        pv = c["b_hx"] * pv + c["a_hx"] * b
        u -= g.dt * (a * c["inv_k_hy"] + pu)
        v += g.dt * (b * c["inv_k_hx"] + pv)
        a = np.diff(v, axis=0)[:, 1:-1] / g.dx
        b = np.diff(u, axis=1)[1:-1, :] / g.dy
        px = c["b_ex"] * px + c["a_ex"] * a
        py = c["b_ey"] * py + c["a_ey"] * b
        e[1:-1, 1:-1] += (
            g.dt / eps[1:-1, 1:-1] * (a * c["inv_k_ex"] + px - b * c["inv_k_ey"] - py)
        )
        e[src.ix, src.iy] -= g.dt * val / eps[src.ix, src.iy]
        trace.append(e[o.x_slice, o.y_slice] @ o.mode_weights.conj())
    dft = (
        g.dt
        * np.exp(-2j * np.pi * g.dt * np.outer(o.frequencies, np.arange(n)))
        @ trace
    )
    return o.freq_weights @ abs(dft) ** 2


def run(out, engine, n):
    mx.set_default_device(mx.gpu)
    sim, eps = setup(engine)
    rows = []
    for _ in range(6):
        mx.reset_peak_memory()
        t = time.perf_counter()
        r = sim.value_and_grad(eps, n)
        mx.eval()
        rows.append(
            [
                time.perf_counter() - t,
                r.forward_time_s,
                r.adjoint_time_s,
                mx.get_peak_memory() / 2**20,
            ]
        )
    key = f"cpml-{n}-{engine}"
    data = {
        "samples": rows,
        "median_s": np.median(rows[1:], axis=0).tolist(),
        "rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "objective": r.objective,
    }
    np.save(out / (key + ".npy"), r.grad_eps_design)
    if engine == "metal":
        ref = np.load(out / f"cpml-{n}-standard.npy")
        data["gradient_rel"] = np.linalg.norm(r.grad_eps_design - ref) / np.linalg.norm(
            ref
        )
        d = np.zeros_like(eps)
        d[sim.design_slice] = np.random.default_rng(73).normal(size=ref.shape)
        h = 1e-4
        fd = (reference(sim, eps + h * d, n) - reference(sim, eps - h * d, n)) / (2 * h)
        ad = np.sum(d[sim.design_slice] * r.grad_eps_design)
        data["direction"] = [fd, ad, abs(ad / fd - 1)]
        assert data["gradient_rel"] < 1e-4 and data["direction"][-1] < 0.02
    (out / (key + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False))
    print(
        key,
        data["median_s"],
        data.get("gradient_rel"),
        data.get("direction"),
        flush=True,
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
