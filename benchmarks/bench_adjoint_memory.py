"""Phase 2 Benchmark: Real Apple M3 Metal peak memory scaling — Reverse-Reconstruction vs Naive Tape AD."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import numpy as np

from maxwell_mlx import device_summary
from maxwell_mlx.core import GaussianPulse, PointSource2D, YeeGrid2D, build_cpml_2d
from maxwell_mlx.fdtd import ModeOverlapObjective, ReverseAdjointFDTD2D
from maxwell_mlx.fdtd.solver2d import _step_tmz_cpml

ROOT = Path(__file__).resolve().parents[1]


def _reset_peak_mem() -> None:
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    elif hasattr(mx.metal, "reset_peak_memory"):
        mx.metal.reset_peak_memory()


def _get_peak_mem_mb() -> float:
    if hasattr(mx, "get_peak_memory"):
        return mx.get_peak_memory() / (1024**2)
    return mx.metal.get_peak_memory() / (1024**2)


def measure_naive_tape_ad(grid: YeeGrid2D, ds: tuple[slice, slice], n_steps: int) -> tuple[float, float]:
    """Run naive full-tape MLX autodiff and return (peak_memory_mb, wall_time_s)."""
    dt = float(grid.dt)
    inv_dx = float(1.0 / grid.dx)
    inv_dy = float(1.0 / grid.dy)
    c = build_cpml_2d(grid)
    ca_ez = mx.ones((grid.nx - 2, grid.ny - 2), dtype=mx.float32)
    ch_x = mx.full((grid.nx - 1, grid.ny), dt, dtype=mx.float32)
    ch_y = mx.full((grid.nx, grid.ny - 1), dt, dtype=mx.float32)

    pulse = GaussianPulse(f0=0.8, fwidth=0.5)
    times = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt
    wave = mx.array((pulse.sample(times) * dt).astype(np.float32))
    t_arr = np.arange(n_steps, dtype=np.float64) * dt
    cos_t = mx.array((np.cos(2.0 * np.pi * 0.8 * t_arr) * dt).astype(np.float32))
    sin_t = mx.array((-np.sin(2.0 * np.pi * 0.8 * t_arr) * dt).astype(np.float32))
    src_x, src_y = grid.npml_x + 4, grid.ny // 2
    mon_x = grid.nx - grid.npml_x - 5
    mon_y = slice(grid.ny // 2 - 8, grid.ny // 2 + 8)
    w_mx = mx.ones((16,), dtype=mx.float32) / 4.0

    eps_des0 = mx.full((ds[0].stop - ds[0].start, ds[1].stop - ds[1].start), 2.5, dtype=mx.float32)

    def forward_loss(eps_des: mx.array) -> mx.array:
        eps_grid = mx.ones((grid.nx, grid.ny), dtype=mx.float32).at[ds].add(eps_des - 1.0)
        cb_ez = dt / eps_grid[1:-1, 1:-1]
        ez = mx.zeros((grid.nx, grid.ny), dtype=mx.float32)
        hx = mx.zeros((grid.nx, grid.ny - 1), dtype=mx.float32)
        hy = mx.zeros((grid.nx - 1, grid.ny), dtype=mx.float32)
        psi_hx_y = mx.zeros_like(hx)
        psi_hy_x = mx.zeros_like(hy)
        psi_ez_x = mx.zeros((grid.nx - 2, grid.ny - 2), dtype=mx.float32)
        psi_ez_y = mx.zeros((grid.nx - 2, grid.ny - 2), dtype=mx.float32)
        re = mx.zeros((16,), dtype=mx.float32)
        im = mx.zeros((16,), dtype=mx.float32)
        for s in range(n_steps):
            ez, hx, hy, psi_hx_y, psi_hy_x, psi_ez_x, psi_ez_y = _step_tmz_cpml(
                ez, hx, hy, psi_hx_y, psi_hy_x, psi_ez_x, psi_ez_y,
                ca_ez, cb_ez, ch_x, ch_y,
                c.b_ex, c.a_ex, c.inv_k_ex, c.b_ey, c.a_ey, c.inv_k_ey,
                c.b_hx, c.a_hx, c.inv_k_hx, c.b_hy, c.a_hy, c.inv_k_hy,
                inv_dx, inv_dy,
            )
            ez = ez.at[src_x, src_y].add(wave[s])
            line = ez[mon_x, mon_y]
            re = re + cos_t[s] * line
            im = im + sin_t[s] * line
        ov_re = mx.sum(w_mx * re)
        ov_im = mx.sum(w_mx * im)
        return ov_re * ov_re + ov_im * ov_im

    mx.eval(eps_des0, wave, cos_t, sin_t)
    _reset_peak_mem()
    t0 = time.perf_counter()
    val, grad = mx.value_and_grad(forward_loss)(eps_des0)
    mx.eval(val, grad)
    wall = time.perf_counter() - t0
    peak_mb = _get_peak_mem_mb()
    return peak_mb, wall


def main() -> None:
    nx = ny = 256
    npml = 16
    grid = YeeGrid2D(nx=nx, ny=ny, dx=0.05, courant=0.95, npml_x=npml, npml_y=npml)
    ds = (slice(36, 220), slice(36, 220))  # 184x184 design box
    eps = np.ones((nx, ny), dtype=np.float64)
    eps[ds] = 2.5

    pulse = GaussianPulse(f0=0.8, fwidth=0.5)
    sources = [PointSource2D(npml + 4, ny // 2, pulse)]
    obj = ModeOverlapObjective(
        x_slice=nx - npml - 5,
        y_slice=slice(ny // 2 - 8, ny // 2 + 8),
        frequencies=np.array([0.8]),
        mode_weights=np.ones(16) / 4.0,
    )
    engine = ReverseAdjointFDTD2D(grid, ds, sources, obj)

    # Warmup compiled kernels
    engine.value_and_grad(eps, n_steps=40)

    steps_list = [100, 200, 400, 800, 1600]
    rows = []
    print(f"Memory scaling benchmark on {nx}x{ny} grid (design box 184x184, Apple M3 16 GB):")

    for n_steps in steps_list:
        _reset_peak_mem()
        res_rev = engine.value_and_grad(eps, n_steps=n_steps)
        rev_peak_mb = _get_peak_mem_mb()
        rev_wall = res_rev.forward_time_s + res_rev.adjoint_time_s

        # Cap naive tape at 800 steps so we don't freeze/swap 16 GB unified memory; extrapolate linearly if skipped
        if n_steps <= 800:
            naive_peak_mb, naive_wall = measure_naive_tape_ad(grid, ds, n_steps)
            naive_measured = True
        else:
            # Linear extrapolation from 400 -> 800 measured slope
            prev400 = next(r for r in rows if r["n_steps"] == 400)
            prev800 = next(r for r in rows if r["n_steps"] == 800)
            slope = (prev800["naive_peak_mb"] - prev400["naive_peak_mb"]) / 400.0
            naive_peak_mb = prev800["naive_peak_mb"] + slope * (n_steps - 800)
            naive_wall = None
            naive_measured = False

        row = {
            "n_steps": n_steps,
            "reverse_peak_mb": round(rev_peak_mb, 1),
            "reverse_boundary_mb": round(res_rev.boundary_bytes / (1024**2), 2),
            "reverse_wall_s": round(rev_wall, 3),
            "naive_peak_mb": round(naive_peak_mb, 1),
            "naive_measured": naive_measured,
            "naive_wall_s": round(naive_wall, 3) if naive_wall is not None else None,
            "memory_reduction_x": round(naive_peak_mb / max(rev_peak_mb, 1e-3), 1),
        }
        rows.append(row)
        tag = "" if naive_measured else " (extrap.)"
        print(
            f"  N_t={n_steps:4d} | Naive tape: {row['naive_peak_mb']:7.1f} MB{tag:<10s} | "
            f"Reverse-Recon: {row['reverse_peak_mb']:6.1f} MB (strips={row['reverse_boundary_mb']:.2f} MB) | "
            f"{row['memory_reduction_x']:5.1f}x smaller"
        )

    payload = {"device": device_summary(), "grid": f"{nx}x{ny}", "design_box": "184x184", "rows": rows}
    out_json = ROOT / "benchmarks" / "phase2_memory_wall.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Plot memory scaling curve
    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=160)
    meas = [r for r in rows if r["naive_measured"]]
    ax.plot(
        [r["n_steps"] for r in meas],
        [r["naive_peak_mb"] for r in meas],
        "o-",
        color="#dc2626",
        linewidth=2.2,
        markersize=6,
        label="Naive Full-Tape MLX Autodiff (measured)",
    )
    if len(meas) < len(rows):
        ax.plot(
            [meas[-1]["n_steps"], rows[-1]["n_steps"]],
            [meas[-1]["naive_peak_mb"], rows[-1]["naive_peak_mb"]],
            "--",
            color="#dc2626",
            alpha=0.65,
            label="Naive Full-Tape (linear extrapolation)",
        )
    ax.plot(
        [r["n_steps"] for r in rows],
        [r["reverse_peak_mb"] for r in rows],
        "s-",
        color="#111827",
        linewidth=2.4,
        markersize=6,
        label="Reverse-Reconstruction Adjoint (maxwell-mlx)",
    )

    last_m = meas[-1]
    ax.annotate(
        f"{last_m['memory_reduction_x']:.1f}× less RAM\n({last_m['reverse_peak_mb']:.0f} MB vs {last_m['naive_peak_mb']:.0f} MB)",
        xy=(last_m["n_steps"], last_m["reverse_peak_mb"]),
        xytext=(last_m["n_steps"] - 260, last_m["naive_peak_mb"] * 0.42),
        arrowprops=dict(arrowstyle="->", color="#111827", lw=1.2),
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f3f4f6", ec="#9ca3af"),
    )

    ax.set_xlabel("FDTD Time Steps ($N_t$)")
    ax.set_ylabel("Peak Metal GPU Memory (MB)")
    ax.set_title("Breaking the FDTD Adjoint Memory Wall on Apple M3 (256×256 Grid)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()

    out_png = ROOT / "docs" / "assets" / "phase2_memory_wall.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved JSON -> {out_json}")
    print(f"Saved plot -> {out_png}")


if __name__ == "__main__":
    main()
