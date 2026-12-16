"""Phase 1 Benchmark: Apple M3 Metal GPU (MLX) vs NumPy CPU 2D FDTD throughput & physics telemetry."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from maxwell_mlx import device_summary
from maxwell_mlx.core import CPMLParams, GaussianPulse, PointProbe2D, PointSource2D, YeeGrid2D, build_cpml_2d
from maxwell_mlx.fdtd import FDTD2D

ROOT = Path(__file__).resolve().parents[1]


def run_numpy_tmz_cpml(grid: YeeGrid2D, n_steps: int) -> tuple[float, float]:
    """Vectorized float32 NumPy CPU reference matching MLX 2D TMz + CPML equations."""
    assert grid.dy is not None
    inv_dx = np.float32(1.0 / grid.dx)
    inv_dy = np.float32(1.0 / grid.dy)
    dt = np.float32(grid.dt)

    c = build_cpml_2d(grid)
    b_ex, a_ex, inv_k_ex = np.array(c.b_ex), np.array(c.a_ex), np.array(c.inv_k_ex)
    b_ey, a_ey, inv_k_ey = np.array(c.b_ey), np.array(c.a_ey), np.array(c.inv_k_ey)
    b_hx, a_hx, inv_k_hx = np.array(c.b_hx), np.array(c.a_hx), np.array(c.inv_k_hx)
    b_hy, a_hy, inv_k_hy = np.array(c.b_hy), np.array(c.a_hy), np.array(c.inv_k_hy)

    ez = np.zeros((grid.nx, grid.ny), dtype=np.float32)
    hx = np.zeros((grid.nx, grid.ny - 1), dtype=np.float32)
    hy = np.zeros((grid.nx - 1, grid.ny), dtype=np.float32)
    psi_hx_y = np.zeros_like(hx)
    psi_hy_x = np.zeros_like(hy)
    psi_ez_x = np.zeros((grid.nx - 2, grid.ny - 2), dtype=np.float32)
    psi_ez_y = np.zeros((grid.nx - 2, grid.ny - 2), dtype=np.float32)

    pulse = GaussianPulse(f0=1.0, fwidth=0.6)
    times = (np.arange(n_steps, dtype=np.float64) + 0.5) * grid.dt
    wave = (pulse.sample(times) * grid.dt).astype(np.float32)
    cx, cy = grid.nx // 2, grid.ny // 2

    t0 = time.perf_counter()
    for step in range(n_steps):
        dez_dy = (ez[:, 1:] - ez[:, :-1]) * inv_dy
        psi_hx_y = b_hy * psi_hx_y + a_hy * dez_dy
        hx -= dt * (dez_dy * inv_k_hy + psi_hx_y)

        dez_dx = (ez[1:, :] - ez[:-1, :]) * inv_dx
        psi_hy_x = b_hx * psi_hy_x + a_hx * dez_dx
        hy += dt * (dez_dx * inv_k_hx + psi_hy_x)

        dhy_dx = (hy[1:, 1:-1] - hy[:-1, 1:-1]) * inv_dx
        psi_ez_x = b_ex * psi_ez_x + a_ex * dhy_dx

        dhx_dy = (hx[1:-1, 1:] - hx[1:-1, :-1]) * inv_dy
        psi_ez_y = b_ey * psi_ez_y + a_ey * dhx_dy

        ez[1:-1, 1:-1] += dt * ((dhy_dx * inv_k_ex + psi_ez_x) - (dhx_dy * inv_k_ey + psi_ez_y))
        ez[cx, cy] += wave[step]
    wall = time.perf_counter() - t0
    mcells_s = (grid.n_cells * n_steps) / (wall * 1e6)
    return wall, mcells_s


def measure_physics_accuracy() -> dict[str, float]:
    """Collect exact quantitative physics accuracy numbers for documentation."""
    metrics: dict[str, float] = {}

    # 1. CPML reflection (TMz & TEz, npml=16)
    for pol in ("TMz", "TEz"):
        dx, npml, n_test, n_ref, n_steps = 0.05, 16, 101, 341, 300
        c_test, c_ref = n_test // 2, n_ref // 2
        off_x, off_y = (n_test - 1 - npml - 3) - c_test, 7
        pulse = GaussianPulse(f0=1.0, fwidth=0.6)
        r_test = FDTD2D(YeeGrid2D(n_test, n_test, dx, npml_x=npml, npml_y=npml), polarization=pol).run(
            n_steps, [PointSource2D(c_test, c_test, pulse)], [PointProbe2D("p", c_test + off_x, c_test + off_y)]
        )
        r_ref = FDTD2D(YeeGrid2D(n_ref, n_ref, dx, npml_x=npml, npml_y=npml), polarization=pol).run(
            n_steps, [PointSource2D(c_ref, c_ref, pulse)], [PointProbe2D("p", c_ref + off_x, c_ref + off_y)]
        )
        peak_ref = float(np.max(np.abs(r_ref.probes["p"])))
        peak_err = float(np.max(np.abs(r_test.probes["p"] - r_ref.probes["p"])))
        metrics[f"cpml_reflection_{pol.lower()}_db"] = round(20.0 * math.log10(peak_err / peak_ref), 2)

    # 2. PEC cavity eigenfrequency (TM11)
    dx, nx, ny, eps_r = 0.05, 61, 49, 2.25
    grid = YeeGrid2D(nx, ny, dx, npml_x=0, npml_y=0)
    f11_exact = (1.0 / (2.0 * math.sqrt(eps_r))) * math.sqrt((1.0 / grid.lx) ** 2 + (1.0 / grid.ly) ** 2)
    pulse = GaussianPulse(f0=f11_exact * 1.2, fwidth=f11_exact * 0.9)
    res = FDTD2D(grid, eps_r=eps_r, polarization="TMz").run(
        3000, [PointSource2D(21, 17, pulse)], [PointProbe2D("c", 37, 29)]
    )
    sig = res.probes["c"]
    spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), n=65536))
    freqs = np.fft.rfftfreq(65536, d=grid.dt)
    band = (freqs > 0.7 * f11_exact) & (freqs < 1.2 * f11_exact)
    f11_sim = float(freqs[band][np.argmax(spec[band])])
    metrics["pec_tm11_rel_error_pct"] = round(abs(f11_sim - f11_exact) / f11_exact * 100.0, 4)

    # 3. Exact discrete Yee symplectic energy drift (500 -> 1200 steps)
    g_e = YeeGrid2D(41, 41, 0.05, npml_x=0, npml_y=0)
    eps_e = np.full((g_e.nx, g_e.ny), 2.0)
    p_e = GaussianPulse(f0=0.8, fwidth=0.6)
    sim_e = FDTD2D(g_e, eps_r=eps_e, polarization="TMz")

    def yee_e(step: int) -> float:
        rp = sim_e.run(step - 1, [PointSource2D(20, 20, p_e)])
        rc = sim_e.run(step, [PointSource2D(20, 20, p_e)])
        ez = rp.final_fields["Ez"].astype(np.float64)
        return 0.5 * float(
            np.sum(eps_e * ez * ez)
            + np.sum(rp.final_fields["Hx"].astype(np.float64) * rc.final_fields["Hx"].astype(np.float64))
            + np.sum(rp.final_fields["Hy"].astype(np.float64) * rc.final_fields["Hy"].astype(np.float64))
        )

    e1, e2 = yee_e(500), yee_e(1200)
    metrics["yee_energy_rel_drift"] = float(f"{abs(e2 - e1) / e1:.2e}")
    return metrics


def main() -> None:
    sizes = [128, 256, 512, 1024]
    n_steps = 400
    rows = []

    print("Measuring physics accuracy telemetry...")
    accuracy = measure_physics_accuracy()
    print("Accuracy:", json.dumps(accuracy, indent=2))

    print("\nRunning throughput benchmark (2D TMz + CPML, float32, 400 steps):")
    for n in sizes:
        grid = YeeGrid2D(nx=n, ny=n, dx=0.05, courant=0.95, npml_x=12, npml_y=12)
        src = [PointSource2D(n // 2, n // 2, GaussianPulse(f0=1.0, fwidth=0.6))]

        # Warmup MLX compiled + eager
        FDTD2D(grid, compiled=True).run(20, src)
        FDTD2D(grid, compiled=False).run(20, src)

        res_comp = FDTD2D(grid, compiled=True).run(n_steps, src)
        res_eager = FDTD2D(grid, compiled=False).run(n_steps, src)
        np_wall, np_mcells = run_numpy_tmz_cpml(grid, n_steps)

        row = {
            "grid": f"{n}x{n}",
            "n_cells": n * n,
            "n_steps": n_steps,
            "numpy_cpu_s": round(np_wall, 4),
            "numpy_cpu_mcells_s": round(np_mcells, 1),
            "mlx_eager_s": round(res_eager.wall_time_s, 4),
            "mlx_eager_mcells_s": round(res_eager.throughput_mcells_s, 1),
            "mlx_compiled_s": round(res_comp.wall_time_s, 4),
            "mlx_compiled_mcells_s": round(res_comp.throughput_mcells_s, 1),
            "speedup_vs_numpy": round(res_comp.throughput_mcells_s / np_mcells, 2),
        }
        rows.append(row)
        print(
            f"  {row['grid']:>9s} | NumPy CPU: {row['numpy_cpu_mcells_s']:7.1f} Mcells/s | "
            f"MLX eager: {row['mlx_eager_mcells_s']:7.1f} | "
            f"MLX compiled: {row['mlx_compiled_mcells_s']:7.1f} Mcells/s "
            f"({row['speedup_vs_numpy']:.2f}x)"
        )

    payload = {
        "device": device_summary(),
        "physics_accuracy": accuracy,
        "throughput": rows,
    }
    out_json = ROOT / "benchmarks" / "phase1_m3_fdtd.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Plot throughput comparison
    labels = [r["grid"] for r in rows]
    x = np.arange(len(labels))
    w = 0.26

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=160)
    b1 = ax.bar(x - w, [r["numpy_cpu_mcells_s"] for r in rows], width=w, label="NumPy CPU (float32)", color="#6b7280")
    b2 = ax.bar(x, [r["mlx_eager_mcells_s"] for r in rows], width=w, label="MLX Metal GPU (eager)", color="#3b82f6")
    b3 = ax.bar(x + w, [r["mlx_compiled_mcells_s"] for r in rows], width=w, label="MLX Metal GPU (mx.compile)", color="#111827")

    for rect, r in zip(b3, rows):
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() * 1.02,
            f"{r['speedup_vs_numpy']:.1f}x",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Throughput (Mcells / s)")
    ax.set_xlabel("2D Grid Size (TMz + CPML, 400 steps)")
    ax.set_title("Apple M3 (16 GB) 2D FDTD Throughput: MLX Metal GPU vs NumPy CPU")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    ax.set_ylim(0, max(r["mlx_compiled_mcells_s"] for r in rows) * 1.18)
    fig.tight_layout()

    out_png = ROOT / "docs" / "assets" / "phase1_m3_throughput.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved JSON -> {out_json}")
    print(f"Saved plot -> {out_png}")


if __name__ == "__main__":
    main()
