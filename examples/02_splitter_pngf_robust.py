"""Flagship Showcase #2 (Phase 3): Sub-millisecond 50:50 silicon photonic power splitter
with PNGF + Fabrication-Robust Min-Max Optimization (±50 nm etch bias) and SVG/GDSII export.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from maxwell_mlx.core.modes import solve_tmz_slab_mode
from maxwell_mlx.pngf import (
    DesignTileMap,
    FDFDGrid2D,
    PNGFEngine2D,
    run_pngf_dbs,
)
from maxwell_mlx.pngf.optimizers import _morphological_variants, _tiles_to_cell_mask
from maxwell_mlx.viz import export_layout_gds, export_layout_svg

ROOT = Path(__file__).resolve().parents[1]


def forward_field(grid, freq, eps, src):
    """Run the straight reference and final independent full solve."""
    from maxwell_mlx.simulation import RHS, Boundary, Grid, Material, Simulation

    sim = Simulation(
        grid=Grid(grid.nx, grid.ny, grid.dx, grid.dy),
        solver="fdfd",
        boundary=Boundary("pml", grid.npml_x, grid.npml_y),
        background=Material(eps_r=eps),
        sources=(RHS(src),),
    )
    return sim.run(frequency=freq).fields["Ez"]


def build_splitter_background(
    nx: int,
    ny: int,
    wg_w: int,
    yc: int,
    y_bot: int,
    y_top: int,
    x_des: slice,
    eps_clad: float,
    eps_core: float,
) -> np.ndarray:
    """Build cladding + left input waveguide + two parallel right output waveguides."""
    eps = np.full((nx, ny), eps_clad, dtype=np.float64)
    hw = wg_w // 2
    eps[: x_des.start, yc - hw : yc - hw + wg_w] = eps_core
    eps[x_des.stop :, y_bot - hw : y_bot - hw + wg_w] = eps_core
    eps[x_des.stop :, y_top - hw : y_top - hw + wg_w] = eps_core
    return eps


def evaluate_three_etch_states(
    engine: PNGFEngine2D,
    tiles: np.ndarray,
    eps_clad: float,
    eps_core: float,
    p_ref: float,
    bias_cells: int = 1,
) -> dict[str, dict[str, float]]:
    """Evaluate exact full-wave total & per-port transmission at Eroded, Nominal, and Dilated states."""
    tmap = engine.tile_map
    full_bg_si = engine.eps_bg > 0.5 * (eps_clad + eps_core)
    cell_nom = _tiles_to_cell_mask(tiles, tmap.tile_size)
    ero_2d, dil_2d = _morphological_variants(
        cell_nom, full_bg_si, tmap.x_slice, tmap.y_slice, bias_cells=bias_cells
    )

    out = {}
    for label, mask2d in [("eroded", ero_2d), ("nominal", cell_nom), ("dilated", dil_2d)]:
        eps_vec = eps_clad + (eps_core - eps_clad) * mask2d.ravel()
        f_mat = engine.eval_design_eps(eps_vec)
        p_bot = float(abs(f_mat[0, 0]) ** 2) / p_ref
        p_top = float(abs(f_mat[1, 0]) ** 2) / p_ref
        out[label] = {
            "p_bot_pct": round(p_bot * 100.0, 2),
            "p_top_pct": round(p_top * 100.0, 2),
            "total_pct": round((p_bot + p_top) * 100.0, 2),
            "imbalance_pct": round(abs(p_bot - p_top) * 100.0, 2),
        }
    return out


def main() -> None:
    # 2D TMz silicon photonic 50:50 power splitter at lambda = 1.55 um
    dx = 0.05  # 50 nm/cell -> 1-cell morphological bias = ±50 nm lithography tolerance!
    nx, ny = 104, 84
    npml = 12
    grid = FDFDGrid2D(nx=nx, ny=ny, dx=dx, npml_x=npml, npml_y=npml)

    eps_clad = 1.0
    eps_core = 8.0  # Effective 2D SOI core
    freq = 1.0 / 1.55
    wg_w = 8  # 0.40 um single-mode waveguide
    yc = ny // 2  # 42
    y_bot = yc - 12  # 30 (center-to-center output pitch = 24 cells = 1.20 um)
    y_top = yc + 12  # 54

    # Design region: 40x40 cells = 2.00 x 2.00 um^2, 20x20 tiles of 100x100 nm (tile_size=2)
    x_des = slice(32, 72)
    y_des = slice(22, 62)
    tmap = DesignTileMap.from_region(grid, x_des, y_des, tile_size=2)
    print(f"Grid: {nx}x{ny} ({grid.n_cells} cells) | Design: {tmap.n_cells_des} cells ({tmap.tile_grid_shape} tiles)")

    # Exact 1D fundamental TMz slab mode across 24-cell cross-section
    span = 12
    eps_1d = np.full(2 * span, eps_clad, dtype=np.float64)
    eps_1d[span - wg_w // 2 : span - wg_w // 2 + wg_w] = eps_core
    n_eff, mode_prof = solve_tmz_slab_mode(eps_1d, dx=dx, freq=freq, mode_index=0)
    print(f"Waveguide fundamental mode n_eff = {n_eff:.4f}")

    # Source plane & output mode-overlap monitors
    src_x = npml + 6  # x = 18
    mon_x = nx - npml - 7  # x = 85

    src = np.zeros((nx, ny), dtype=np.complex128)
    src[src_x, yc - span : yc + span] = mode_prof

    # Reference power on an infinite straight waveguide (exact FDFD normalization)
    eps_straight = np.full((nx, ny), eps_clad, dtype=np.float64)
    eps_straight[:, yc - wg_w // 2 : yc - wg_w // 2 + wg_w] = eps_core
    t0_fdfd = time.perf_counter()
    ez_ref = forward_field(grid, freq, eps_straight, src)
    full_fdfd_s = time.perf_counter() - t0_fdfd
    p_ref = float(abs(np.sum(mode_prof * ez_ref[mon_x, yc - span : yc + span])) ** 2)
    print(f"Full 2D FDFD single solve: {full_fdfd_s*1e3:.2f} ms | Reference power p_ref = {p_ref:.4e}")

    # Two output port monitors (bottom & top waveguides)
    m_bot = np.zeros((nx, ny), dtype=np.complex128)
    m_bot[mon_x, y_bot - span : y_bot + span] = mode_prof
    m_top = np.zeros((nx, ny), dtype=np.complex128)
    m_top[mon_x, y_top - span : y_top + span] = mode_prof
    monitors = np.stack([m_bot.ravel(), m_top.ravel()], axis=1)

    eps_bg = build_splitter_background(nx, ny, wg_w, yc, y_bot, y_top, x_des, eps_clad, eps_core)

    # Precompute PNGF matrices ONCE (shared for both Standard and Robust runs!)
    engine = PNGFEngine2D(grid, freq, eps_bg, tmap, src, monitors)
    print(
        f"PNGF precompute: {engine.precompute_time_s:.2f}s (LU={engine.lu_time_s*1e3:.1f} ms) | "
        f"Green matrix RAM: {engine.active_matrix_memory_mb:.1f} MiB active / {engine.matrix_memory_mb:.1f} MiB with reset copy"
    )

    # Micro-benchmark: single rank-8 symmetric tile-pair evaluation vs full FDFD
    sample_locs = np.concatenate([tmap.tile_to_local[25], tmap.tile_to_local[34]])
    t0_trial = time.perf_counter()
    for _ in range(500):
        engine.eval_update(sample_locs, 7.0)
    pngf_trial_ms = (time.perf_counter() - t0_trial) * 1e3 / 500.0
    single_eval_speedup = (full_fdfd_s * 1e3) / pngf_trial_ms
    print(
        f"Single trial eval: PNGF = {pngf_trial_ms:.4f} ms vs Full FDFD = {full_fdfd_s*1e3:.2f} ms "
        f"-> {single_eval_speedup:.0f}x speedup!"
    )

    # Target-matched 50:50 FoM (strictly bounded, rewards equal 50% per port)
    def splitter_fom(f_mat: np.ndarray) -> float:
        p1 = float(abs(f_mat[0, 0]) ** 2) / p_ref
        p2 = float(abs(f_mat[1, 0]) ** 2) / p_ref
        # Cap total transmission at one, then penalize imbalance and target errors.
        return min(p1 + p2, 1.0) - 2.0 * abs(p1 - p2) - 0.5 * ((p1 - 0.5) ** 2 + (p2 - 0.5) ** 2)

    # ---------------- Run 1: Standard Connectivity-Aware PNGF DBS (Nominal Only) ----------------
    print("\n[Run 1] Standard Connectivity-Aware PNGF DBS (Nominal only)...")
    engine.reset()
    res_std = run_pngf_dbs(
        engine,
        splitter_fom,
        eps_clad=eps_clad,
        eps_core=eps_core,
        symmetry_y=True,
        connectivity_aware=True,
        robust_bias_cells=0,
        max_sweeps=8,
        seed=42,
    )
    eval_std = evaluate_three_etch_states(engine, res_std.best_tiles, eps_clad, eps_core, p_ref, bias_cells=1)
    ez_std = engine.solve_full_field_current()
    eps_std_full = tmap.local_eps_to_full(eps_bg, engine.eps_des)
    print(
        f"  Standard DBS done in {res_std.wall_time_s:.2f}s ({res_std.n_evals} evals, {res_std.mean_eval_ms:.3f} ms/eval)\n"
        f"    Eroded (-50nm): {eval_std['eroded']['total_pct']:.2f}% | "
        f"Nominal: {eval_std['nominal']['total_pct']:.2f}% | "
        f"Dilated (+50nm): {eval_std['dilated']['total_pct']:.2f}%"
    )

    # ---------------- Run 2: Fabrication-Robust Min-Max PNGF DBS (±50 nm bias) ----------------
    print("\n[Run 2] Fabrication-Robust Min-Max PNGF DBS (±50 nm etch bias)...")
    engine.reset()
    res_rob = run_pngf_dbs(
        engine,
        splitter_fom,
        eps_clad=eps_clad,
        eps_core=eps_core,
        symmetry_y=True,
        connectivity_aware=True,
        robust_bias_cells=1,
        robust_mean_weight=0.15,
        fom_upper_bound=1.0,
        max_sweeps=8,
        seed=42,
    )
    eval_rob = evaluate_three_etch_states(engine, res_rob.best_tiles, eps_clad, eps_core, p_ref, bias_cells=1)
    ez_rob = engine.solve_full_field_current()
    eps_rob_full = tmap.local_eps_to_full(eps_bg, engine.eps_des)
    print(
        f"  Robust DBS done in {res_rob.wall_time_s:.2f}s ({res_rob.n_evals} evals, {res_rob.mean_eval_ms:.3f} ms/eval)\n"
        f"    Eroded (-50nm): {eval_rob['eroded']['total_pct']:.2f}% | "
        f"Nominal: {eval_rob['nominal']['total_pct']:.2f}% | "
        f"Dilated (+50nm): {eval_rob['dilated']['total_pct']:.2f}%"
    )

    # Verify PNGF exactness on the final optimized robust splitter against fresh full FDFD!
    ez_check = forward_field(grid, freq, eps_rob_full, src)
    f_check = monitors.T @ ez_check.ravel()[:, None]
    final_pngf_err = float(np.linalg.norm(res_rob.best_f_nom - f_check) / np.linalg.norm(f_check))
    print(f"\nFinal PNGF vs fresh Full-FDFD verification error: {final_pngf_err:.3e}")

    # Export research layouts in SVG & binary GDSII v6.0 layout of the robust splitter (interior region)
    interior_mask = eps_rob_full[npml : nx - npml, npml : ny - npml] > 0.5 * (eps_clad + eps_core)
    svg_path = export_layout_svg(interior_mask, ROOT / "docs" / "assets" / "phase3_splitter_robust.svg", dx=dx)
    gds_path = export_layout_gds(
        interior_mask,
        ROOT / "docs" / "assets" / "phase3_splitter_robust.gds",
        dx_um=dx,
        cell_name="SPLITTER_50_50_ROBUST",
    )
    print(f"Exported SVG ({svg_path.stat().st_size / 1024:.1f} KiB) -> {svg_path}")
    print(f"Exported GDSII ({gds_path.stat().st_size / 1024:.1f} KiB) -> {gds_path}")

    # ---------------- Generate 4-Panel Publication Summary Figure ----------------
    extent = [0.0, (nx - 1) * dx, 0.0, (ny - 1) * dx]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), dpi=160)

    # Panel 1: Standard DBS Geometry
    ax = axes[0, 0]
    ax.imshow(eps_std_full.T, origin="lower", extent=extent, cmap="Greys", vmin=1.0, vmax=9.5)
    ax.add_patch(
        plt.Rectangle(
            (x_des.start * dx, y_des.start * dx),
            (x_des.stop - x_des.start) * dx,
            (y_des.stop - y_des.start) * dx,
            fill=False, edgecolor="#6b7280", linestyle="--", linewidth=1.2,
        )
    )
    ax.set_xlim(npml * dx, (nx - 1 - npml) * dx)
    ax.set_ylim(npml * dx, (ny - 1 - npml) * dx)
    std_worst = min(eval_std[k]["total_pct"] for k in ("eroded", "nominal", "dilated"))
    ax.set_title(
        f"Standard PNGF DBS ({res_std.wall_time_s:.2f}s)\n"
        f"Nom={eval_std['nominal']['total_pct']:.1f}%, Worst(±50nm)={std_worst:.1f}%",
        fontsize=10,
    )
    ax.set_xlabel("x (μm)")
    ax.set_ylabel("y (μm)")

    # Panel 2: Fabrication-Robust Min-Max Geometry
    ax = axes[0, 1]
    ax.imshow(eps_rob_full.T, origin="lower", extent=extent, cmap="Greys", vmin=1.0, vmax=9.5)
    ax.add_patch(
        plt.Rectangle(
            (x_des.start * dx, y_des.start * dx),
            (x_des.stop - x_des.start) * dx,
            (y_des.stop - y_des.start) * dx,
            fill=False, edgecolor="#2563eb", linestyle="--", linewidth=1.3,
        )
    )
    ax.set_xlim(npml * dx, (nx - 1 - npml) * dx)
    ax.set_ylim(npml * dx, (ny - 1 - npml) * dx)
    rob_worst = min(eval_rob[k]["total_pct"] for k in ("eroded", "nominal", "dilated"))
    ax.set_title(
        f"Robust Min-Max PNGF DBS ({res_rob.wall_time_s:.2f}s)\n"
        f"Nom={eval_rob['nominal']['total_pct']:.1f}%, Worst(±50nm)={rob_worst:.1f}%",
        fontsize=10,
    )
    ax.set_xlabel("x (μm)")
    ax.set_ylabel("y (μm)")

    # Panel 3: Full-Wave |Ez| Field of Robust 50:50 Splitter
    ax = axes[1, 0]
    ez_mag = np.abs(ez_rob)
    vmax = float(np.percentile(ez_mag, 99.4))
    im = ax.imshow(ez_mag.T, origin="lower", extent=extent, cmap="inferno", vmin=0.0, vmax=vmax)
    xs = np.linspace(0.0, (nx - 1) * dx, nx)
    ys = np.linspace(0.0, (ny - 1) * dx, ny)
    ax.contour(xs, ys, eps_rob_full.T, levels=[4.5], colors="white", linewidths=0.85, alpha=0.85)
    ax.set_xlim(npml * dx, (nx - 1 - npml) * dx)
    ax.set_ylim(npml * dx, (ny - 1 - npml) * dx)
    ax.set_title("Full-Wave $|E_z|$ of Robust 50:50 Splitter (λ = 1.55 μm)", fontsize=10)
    ax.set_xlabel("x (μm)")
    ax.set_ylabel("y (μm)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="$|E_z|$ (a.u.)")

    # Panel 4: Etch-Bias Robustness Comparison Bar Chart
    ax = axes[1, 1]
    states = ["Over-Etched\n(-50 nm)", "Nominal\n(0 nm)", "Under-Etched\n(+50 nm)"]
    keys = ["eroded", "nominal", "dilated"]
    x_pos = np.arange(len(states))
    w = 0.34
    std_vals = [eval_std[k]["total_pct"] for k in keys]
    rob_vals = [eval_rob[k]["total_pct"] for k in keys]
    b1 = ax.bar(x_pos - w / 2, std_vals, width=w, color="#9ca3af", label="Standard DBS (Nominal Only)")
    b2 = ax.bar(x_pos + w / 2, rob_vals, width=w, color="#111827", label="Robust Min-Max PNGF DBS")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(states)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Total Transmission (%)")
    ax.set_title(
        f"Fabrication Tolerance (±50 nm) | Single-Eval Speedup: {single_eval_speedup:.0f}×",
        fontsize=10,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)

    fig.tight_layout()
    summary_png = ROOT / "docs" / "assets" / "phase3_pngf_splitter_robust.png"
    fig.savefig(summary_png, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Save reproducible benchmark JSON
    est_fdfd_std_s = res_std.n_evals * full_fdfd_s
    est_fdfd_rob_s = res_rob.n_evals * full_fdfd_s
    bench_payload = {
        "grid": f"{nx}x{ny}",
        "design_cells": tmap.n_cells_des,
        "tile_grid": list(tmap.tile_grid_shape),
        "dx_um": dx,
        "precompute_time_s": round(engine.precompute_time_s, 3),
        "green_matrix_active_mib": round(engine.active_matrix_memory_mb, 2),
        "green_matrix_retained_mib": round(engine.matrix_memory_mb, 2),
        # Legacy field follows matrix_memory_mb, which includes reset copies since f12534d.
        "green_matrix_ram_mb": round(engine.matrix_memory_mb, 2),
        "full_fdfd_eval_ms": round(full_fdfd_s * 1e3, 3),
        "pngf_trial_eval_ms": round(pngf_trial_ms, 4),
        "single_eval_speedup_x": round(single_eval_speedup, 1),
        "final_pngf_vs_fdfd_rel_error": float(f"{final_pngf_err:.3e}"),
        "standard_dbs": {
            "wall_time_s": round(res_std.wall_time_s, 3),
            "n_evals": res_std.n_evals,
            "n_accepted": res_std.n_accepted,
            "mean_eval_ms": round(res_std.mean_eval_ms, 4),
            "equivalent_full_fdfd_s": round(est_fdfd_std_s, 1),
            "end_to_end_speedup_vs_fdfd_x": round(est_fdfd_std_s / (engine.precompute_time_s + res_std.wall_time_s), 1),
            "etch_states": eval_std,
            "worst_case_pct": std_worst,
        },
        "robust_minmax_dbs": {
            "wall_time_s": round(res_rob.wall_time_s, 3),
            "n_evals": res_rob.n_evals,
            "n_accepted": res_rob.n_accepted,
            "mean_eval_ms": round(res_rob.mean_eval_ms, 4),
            "equivalent_full_fdfd_s": round(est_fdfd_rob_s, 1),
            "end_to_end_speedup_vs_fdfd_x": round(est_fdfd_rob_s / (engine.precompute_time_s + res_rob.wall_time_s), 1),
            "etch_states": eval_rob,
            "worst_case_pct": rob_worst,
            "worst_case_gain_pp": round(rob_worst - std_worst, 2),
            "worst_case_gain_pct": round(rob_worst - std_worst, 2),
        },
    }
    out_json = ROOT / "benchmarks" / "phase3_pngf_splitter.json"
    out_json.write_text(json.dumps(bench_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved JSON -> {out_json}")
    print(f"Saved PNG  -> {summary_png}")


if __name__ == "__main__":
    main()
