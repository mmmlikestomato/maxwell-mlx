"""Flagship Showcase #1 (Phase 2): Freeform 90-degree silicon photonic waveguide bend via
memory-wall-free Reverse-Reconstruction Adjoint in Apple MLX.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import numpy as np
from PIL import Image

from maxwell_mlx._examples import time_domain
from maxwell_mlx.core import (
    GaussianPulse,
    UnidirectionalModeSource2D,
    YeeGrid2D,
    solve_tmz_slab_mode,
)
from maxwell_mlx.fdtd import ModeOverlapObjective, ReverseAdjointFDTD2D
from maxwell_mlx.opt import binarization_metric, build_conic_kernel, density_to_eps

ROOT = Path(__file__).resolve().parents[1]


def build_base_eps(
    nx: int,
    ny: int,
    wg_w: int,
    x_des: slice,
    y_des: slice,
    eps_clad: float,
    eps_core: float,
) -> np.ndarray:
    """Create cladding background + input (left->design) & output (design->top) silicon waveguides."""
    eps = np.full((nx, ny), eps_clad, dtype=np.float64)
    yc = (y_des.start + y_des.stop) // 2
    xc = (x_des.start + x_des.stop) // 2
    half_w = wg_w // 2
    # Left input waveguide extending into left PML
    eps[: x_des.start, yc - half_w : yc - half_w + wg_w] = eps_core
    # Top output waveguide extending into top PML
    eps[xc - half_w : xc - half_w + wg_w, y_des.stop :] = eps_core
    return eps


def compute_reference_straight_power(
    grid: YeeGrid2D,
    wg_w: int,
    yc: int,
    src_x: int,
    mon_x: int,
    eps_clad: float,
    eps_core: float,
    freq: float,
    pulse: GaussianPulse,
    mode_profile: np.ndarray,
    n_eff: float,
    mon_y_slice: slice,
    n_steps: int,
) -> float:
    """Measure reference transmitted mode-overlap power |c_ref|^2 on a straight waveguide."""
    eps_ref = np.full((grid.nx, grid.ny), eps_clad, dtype=np.float64)
    half_w = wg_w // 2
    eps_ref[:, yc - half_w : yc - half_w + wg_w] = eps_core

    src = [UnidirectionalModeSource2D(src_x, mon_y_slice, pulse, profile=mode_profile, n_eff=n_eff)]
    obj = ModeOverlapObjective(
        x_slice=mon_x,
        y_slice=mon_y_slice,
        frequencies=np.array([freq]),
        mode_weights=mode_profile,
    )
    # Use small dummy design slice strictly inside non-PML region just to reuse exact monitor code
    ds_dummy = (slice(grid.npml_x + 4, grid.npml_x + 8), slice(yc - 2, yc + 2))
    eng = ReverseAdjointFDTD2D(grid, ds_dummy, src, obj)
    res = eng.value_and_grad(eps_ref, n_steps=n_steps)
    return float(np.abs(res.overlaps[0]) ** 2)


def render_opt_frame(
    eps_full: np.ndarray,
    ez_field: np.ndarray,
    dx: float,
    x_des: slice,
    y_des: slice,
    npml: int,
    it: int,
    trans_pct: float,
    bin_score: float,
    beta: float,
) -> Image.Image:
    """Render side-by-side (Permittivity + |Ez|) frame for topology evolution GIF."""
    nx, ny = eps_full.shape
    extent = [0.0, (nx - 1) * dx, 0.0, (ny - 1) * dx]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), dpi=105)

    # Panel 1: Permittivity / Topology
    ax0 = axes[0]
    ax0.imshow(eps_full.T, origin="lower", extent=extent, cmap="Greys", vmin=1.0, vmax=9.5)
    rect_d = plt.Rectangle(
        (x_des.start * dx, y_des.start * dx),
        (x_des.stop - x_des.start) * dx,
        (y_des.stop - y_des.start) * dx,
        fill=False,
        edgecolor="#2563eb",
        linestyle="--",
        linewidth=1.2,
    )
    ax0.add_patch(rect_d)
    ax0.set_title(f"Topology (iter {it:02d}, β={beta:.0f}, bin={bin_score*100:.0f}%)", fontsize=9.5)
    ax0.set_xlabel("x (μm)")
    ax0.set_ylabel("y (μm)")

    # Panel 2: Wave Field Ez
    ax1 = axes[1]
    peak = max(float(np.percentile(np.abs(ez_field), 99.5)), 1e-6)
    ax1.imshow(ez_field.T, origin="lower", extent=extent, cmap="RdBu_r", vmin=-peak, vmax=peak)
    xs = np.linspace(0.0, (nx - 1) * dx, nx)
    ys = np.linspace(0.0, (ny - 1) * dx, ny)
    ax1.contour(xs, ys, eps_full.T, levels=[4.5], colors="black", linewidths=0.8, alpha=0.8)
    ax1.set_title(f"Wave Field $E_z$  |  Transmission = {trans_pct:.1f}%", fontsize=9.5)
    ax1.set_xlabel("x (μm)")
    ax1.set_ylabel("y (μm)")

    for ax in axes:
        ax.set_xlim(npml * dx, (nx - 1 - npml) * dx)
        ax.set_ylim(npml * dx, (ny - 1 - npml) * dx)

    fig.tight_layout()
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    img = Image.fromarray(rgba).convert("RGB").quantize(colors=128)
    plt.close(fig)
    return img


def main() -> None:
    # 2D TMz effective-index SOI waveguide bend at lambda = 1.55 um (broadband 1.50-1.60 um)
    dx = 0.04  # um (38.75 cells / vacuum wavelength, ~13.7 cells / silicon wavelength)
    nx = ny = 128
    npml = 14
    grid = YeeGrid2D(nx=nx, ny=ny, dx=dx, courant=0.95, npml_x=npml, npml_y=npml)

    eps_clad = 1.0  # Air cladding
    eps_core = 8.0  # Effective 2D SOI core permittivity (n_eff_slab = 2.83)
    wg_w = 10  # 0.40 um single-mode waveguide width
    wavelengths = np.array([1.50, 1.55, 1.60], dtype=np.float64)
    freqs = 1.0 / wavelengths
    freq_c = float(freqs[1])

    # Design region: 44x44 cells = 1.76 x 1.76 um^2 centered at (64, 64)
    # Input arm = 24 cells (0.96 um) from source to design box -> eliminates near-field Purcell feedback
    x_des = slice(42, 86)
    y_des = slice(42, 86)
    xc, yc = 64, 64
    design_shape = (x_des.stop - x_des.start, y_des.stop - y_des.start)

    # Exact 1D TMz fundamental slab mode profile at each wavelength across a 36-cell cross-section
    span = 18
    mode_slice_y = slice(yc - span, yc + span)
    mode_slice_x = slice(xc - span, xc + span)
    eps_1d = np.full(2 * span, eps_clad, dtype=np.float64)
    eps_1d[span - wg_w // 2 : span - wg_w // 2 + wg_w] = eps_core
    mode_profs = []
    n_effs = []
    for f in freqs:
        ne, mp = solve_tmz_slab_mode(eps_1d, dx=dx, freq=float(f), mode_index=0)
        n_effs.append(ne)
        mode_profs.append(mp)
    mode_profs_arr = np.stack(mode_profs, axis=0)
    n_eff_c = float(n_effs[1])
    mode_prof_c = mode_profs[1]
    print(f"Fundamental TMz waveguide mode n_eff(1.55 um) = {n_eff_c:.4f}")

    pulse = GaussianPulse(f0=freq_c, fwidth=0.45 * freq_c, cutoff_sigmas=4.0, amplitude=1.0)
    src_x = npml + 4  # x = 18 (24 cells = 0.96 um left of design box)
    mon_y_top = ny - npml - 5  # y = 109 (23 cells = 0.92 um above design box)
    mon_x_ref = ny - npml - 5  # x = 109 on straight reference waveguide
    n_steps = 1050

    # Measure straight waveguide reference power at all 3 wavelengths
    eps_ref = np.full((nx, ny), eps_clad, dtype=np.float64)
    eps_ref[:, yc - wg_w // 2 : yc - wg_w // 2 + wg_w] = eps_core
    src_ref = [UnidirectionalModeSource2D(src_x, mode_slice_y, pulse, profile=mode_prof_c, n_eff=n_eff_c)]
    obj_ref = ModeOverlapObjective(
        x_slice=mon_x_ref,
        y_slice=mode_slice_y,
        frequencies=freqs,
        mode_weights=mode_profs_arr,
    )
    ds_dummy = (slice(npml + 6, npml + 10), slice(yc - 2, yc + 2))
    res_ref = ReverseAdjointFDTD2D(grid, ds_dummy, src_ref, obj_ref).value_and_grad(eps_ref, n_steps=n_steps)
    ref_powers = np.abs(res_ref.overlaps) ** 2
    print("Straight reference powers |c_ref|^2 =", np.round(ref_powers, 4))

    base_eps = build_base_eps(nx, ny, wg_w, x_des, y_des, eps_clad, eps_core)
    sources = [UnidirectionalModeSource2D(src_x, mode_slice_y, pulse, profile=mode_prof_c, n_eff=n_eff_c)]
    obj = ModeOverlapObjective(
        x_slice=mode_slice_x,
        y_slice=mon_y_top,
        frequencies=freqs,
        mode_weights=mode_profs_arr,
        freq_weights=np.array([0.25, 0.50, 0.25]),
        norm_powers=ref_powers,
        target_transmissions=np.ones(3, dtype=np.float64),
    )
    engine = ReverseAdjointFDTD2D(grid, (x_des, y_des), sources, obj)

    # Differentiable conic filter (radius 2.8 cells = 112 nm) + continuation beta-projection
    kernel = build_conic_kernel(2.8)
    # Initialize with gentle diagonal fill so wave reaches output port cleanly at iter 0
    rho = np.full(design_shape, 0.5, dtype=np.float32)

    # Adam optimizer state (maximize normalized transmission J)
    lr = 0.08
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
    m_adam = np.zeros_like(rho)
    v_adam = np.zeros_like(rho)

    # Continuation schedule: (n_iters, beta)
    schedule = [(20, 2.0), (20, 4.0), (20, 8.0), (20, 16.0), (20, 32.0)]
    total_iters = sum(n for n, _ in schedule)

    history = {"iter": [], "transmission": [], "binarization": [], "beta": []}
    gif_frames: list[Image.Image] = []
    init_eps = None
    init_ez = None

    t_opt_start = time.perf_counter()
    it_global = 0

    for n_stage, beta in schedule:
        for _ in range(n_stage):
            it_global += 1
            rho_mx = mx.array(rho)

            def map_eps(r: mx.array) -> mx.array:
                return density_to_eps(r, eps_clad, eps_core, kernel=kernel, beta=beta, eta=0.5)

            eps_des_mx = map_eps(rho_mx)
            mx.eval(eps_des_mx)
            eps_des_np = np.array(eps_des_mx, dtype=np.float64)

            eps_full = base_eps.copy()
            eps_full[x_des, y_des] = eps_des_np

            res = engine.value_and_grad(eps_full, n_steps=n_steps)
            trans = float(np.dot(np.array([0.25, 0.50, 0.25]), res.transmissions))
            rho_phys = (eps_des_np - eps_clad) / (eps_core - eps_clad)
            bin_sc = binarization_metric(rho_phys)

            history["iter"].append(it_global)
            history["transmission"].append(trans)
            history["binarization"].append(bin_sc)
            history["beta"].append(beta)

            if it_global == 1:
                init_eps = eps_full.copy()
                init_ez = time_domain(grid, init_eps, sources).run(n_steps=460).fields["Ez"]

            # Backprop dJ/d(eps_des) through conic filter + tanh projection via mx.vjp
            _, vjp_rho = mx.vjp(map_eps, [rho_mx], [mx.array(res.grad_eps_design.astype(np.float32))])
            mx.eval(vjp_rho[0])
            g_rho = np.array(vjp_rho[0], dtype=np.float32)

            # Enforce mirror symmetry across anti-diagonal (x_local <-> y_local) for clean 90° bend
            g_rho = 0.5 * (g_rho + g_rho.T[::-1, ::-1])

            # Adam ascent step
            m_adam = beta1 * m_adam + (1.0 - beta1) * g_rho
            v_adam = beta2 * v_adam + (1.0 - beta2) * (g_rho * g_rho)
            m_hat = m_adam / (1.0 - beta1**it_global)
            v_hat = v_adam / (1.0 - beta2**it_global)
            rho = np.clip(rho + lr * m_hat / (np.sqrt(v_hat) + eps_adam), 0.0, 1.0)
            rho = 0.5 * (rho + rho.T[::-1, ::-1])

            if it_global == 1 or it_global % 5 == 0 or it_global == total_iters:
                ez_vis = time_domain(grid, eps_full, sources).run(n_steps=460).fields["Ez"]
                gif_frames.append(
                    render_opt_frame(
                        eps_full, ez_vis, dx, x_des, y_des, npml, it_global, trans * 100.0, bin_sc, beta
                    )
                )
                print(
                    f"  iter {it_global:3d}/{total_iters} (β={beta:4.1f}) | "
                    f"T = {trans*100:5.2f}% | bin = {bin_sc*100:5.1f}% | "
                    f"fwd={res.forward_time_s*1e3:.0f}ms adj={res.adjoint_time_s*1e3:.0f}ms"
                )

    opt_wall = time.perf_counter() - t_opt_start

    # Final hard-binarized evaluation (strictly {eps_clad, eps_core}!)
    eps_final_cont = np.array(
        density_to_eps(mx.array(rho), eps_clad, eps_core, kernel=kernel, beta=32.0, eta=0.5),
        dtype=np.float64,
    )
    rho_bin = (eps_final_cont >= 0.5 * (eps_clad + eps_core)).astype(np.float64)
    eps_binary = base_eps.copy()
    eps_binary[x_des, y_des] = eps_clad + (eps_core - eps_clad) * rho_bin
    res_bin = engine.value_and_grad(eps_binary, n_steps=n_steps)
    trans_binary = float(np.dot(np.array([0.25, 0.50, 0.25]), res_bin.transmissions))
    trans_per_wl = [round(float(t) * 100.0, 2) for t in res_bin.transmissions]
    ez_final = time_domain(grid, eps_binary, sources).run(n_steps=460).fields["Ez"]
    gif_frames.append(
        render_opt_frame(
            eps_binary, ez_final, dx, x_des, y_des, npml, total_iters, trans_binary * 100.0, 1.0, 999.0
        )
    )

    print(
        f"\nOptimization finished in {opt_wall:.1f}s\n"
        f"  Initial transmission   : {history['transmission'][0]*100:.2f}%\n"
        f"  Final continuous T     : {history['transmission'][-1]*100:.2f}%\n"
        f"  Final HARD BINARY T    : {trans_binary*100:.2f}% (per λ 1.50/1.55/1.60 μm: {trans_per_wl})\n"
        f"  Reconstruction storage ({n_steps} steps + final fields): {res_bin.boundary_bytes / 1024:.1f} KiB "
        f"(vs {res_bin.naive_volume_bytes / (1024**2):.1f} MiB estimated full-volume tape)"
    )

    # Save evolution GIF
    gif_path = ROOT / "docs" / "assets" / "phase2_waveguide_bend_opt.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=260,
        loop=0,
        optimize=True,
    )

    # Save 3-panel summary figure
    extent = [0.0, (nx - 1) * dx, 0.0, (ny - 1) * dx]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=160)

    # Panel 1: Optimized Binary Geometry
    ax0 = axes[0]
    ax0.imshow(eps_binary.T, origin="lower", extent=extent, cmap="Greys", vmin=1.0, vmax=9.5)
    rect_d = plt.Rectangle(
        (x_des.start * dx, y_des.start * dx),
        (x_des.stop - x_des.start) * dx,
        (y_des.stop - y_des.start) * dx,
        fill=False,
        edgecolor="#2563eb",
        linestyle="--",
        linewidth=1.2,
    )
    ax0.add_patch(rect_d)
    ax0.set_xlim(npml * dx, (nx - 1 - npml) * dx)
    ax0.set_ylim(npml * dx, (ny - 1 - npml) * dx)
    ax0.set_title(f"Optimized Binary Bend (T = {trans_binary*100:.1f}%)", fontsize=10.5)
    ax0.set_xlabel("x (μm)")
    ax0.set_ylabel("y (μm)")

    # Panel 2: Wave Field in Optimized Binary Bend
    ax1 = axes[1]
    peak = max(float(np.percentile(np.abs(ez_final), 99.5)), 1e-6)
    ax1.imshow(ez_final.T, origin="lower", extent=extent, cmap="RdBu_r", vmin=-peak, vmax=peak)
    xs = np.linspace(0.0, (nx - 1) * dx, nx)
    ys = np.linspace(0.0, (ny - 1) * dx, ny)
    ax1.contour(xs, ys, eps_binary.T, levels=[4.5], colors="black", linewidths=0.85, alpha=0.85)
    ax1.set_xlim(npml * dx, (nx - 1 - npml) * dx)
    ax1.set_ylim(npml * dx, (ny - 1 - npml) * dx)
    ax1.set_title("Full-Wave $E_z$ Propagation", fontsize=10.5)
    ax1.set_xlabel("x (μm)")
    ax1.set_ylabel("y (μm)")

    # Panel 3: Convergence Curve
    ax2 = axes[2]
    ax2.plot(
        history["iter"],
        [t * 100.0 for t in history["transmission"]],
        "-",
        color="#111827",
        linewidth=2.2,
        label="Transmission (%)",
    )
    ax2.plot(
        history["iter"],
        [b * 100.0 for b in history["binarization"]],
        "--",
        color="#2563eb",
        linewidth=1.8,
        label="Binarization (%)",
    )
    ax2.axhline(trans_binary * 100.0, color="#16a34a", linestyle=":", linewidth=1.4, label=f"Hard Binary ({trans_binary*100:.1f}%)")
    ax2.set_xlabel("Optimization Iteration")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title(f"Convergence ({opt_wall:.1f}s optimization)", fontsize=10.5)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.tight_layout()
    summary_png = ROOT / "docs" / "assets" / "phase2_waveguide_bend_summary.png"
    fig.savefig(summary_png, dpi=160, bbox_inches="tight")
    plt.close(fig)

    summary_json = ROOT / "benchmarks" / "phase2_waveguide_bend.json"
    summary_json.write_text(
        json.dumps(
            {
                "opt_wall_time_s": round(opt_wall, 2),
                "n_iters": total_iters,
                "initial_transmission_pct": round(history["transmission"][0] * 100.0, 2),
                "final_continuous_transmission_pct": round(history["transmission"][-1] * 100.0, 2),
                "final_hard_binary_transmission_pct": round(trans_binary * 100.0, 2),
                "n_steps": n_steps,
                "reconstruction_storage_bytes": res_bin.boundary_bytes,
                "estimated_volume_tape_bytes": res_bin.naive_volume_bytes,
                # Keep the original binary-unit fields for older readers.
                "boundary_memory_kb": round(res_bin.boundary_bytes / 1024.0, 2),
                "naive_tape_memory_mb": round(res_bin.naive_volume_bytes / (1024**2), 2),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved GIF ({gif_path.stat().st_size / 1024:.1f} KiB) -> {gif_path}")
    print(f"Saved PNG -> {summary_png}")


if __name__ == "__main__":
    main()
