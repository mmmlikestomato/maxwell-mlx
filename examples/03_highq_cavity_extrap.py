"""Phase 4 example — MLX cavity sensitivity and synthetic filter optimization.

Part A compares central differences of truncated and extrapolated spectra with
a 45,000-step MLX reference using the same permittivity increment (0.002).
The resonance estimate uses the first 12,000 samples of the baseline trace.

Part B optimizes an analytical two-pole signal for 45 Adam iterations. The
short record uses about 1/6.6 of the long record's samples. The extrapolated
solution retains a -0.41 dB center dip. No FDTD timing is measured in Part B.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from maxwell_mlx._examples import time_domain
from maxwell_mlx.core import GaussianPulse, PointProbe2D, PointSource2D, YeeGrid2D
from maxwell_mlx.extrap import (
    delayed_convergence_theory,
    extrapolate_dft,
    extrapolate_dft_vjp,
)

ROOT = Path(__file__).resolve().parents[1]


def experiment_a_mlx_cavity_delayed_convergence() -> dict:
    """Measure truncation errors against a long-window finite-difference reference."""
    dx = 0.05
    nx, ny = 29, 25  # Lx = 1.4, Ly = 1.2
    grid = YeeGrid2D(nx=nx, ny=ny, dx=dx, courant=0.95, npml_x=0, npml_y=0)
    eps_bg = 2.2
    f11 = (1.0 / (2.0 * math.sqrt(eps_bg))) * math.sqrt((1.0 / grid.lx) ** 2 + (1.0 / grid.ly) ** 2)
    q_target = 160.0
    sigma_e = eps_bg * (2.0 * math.pi * f11) / q_target

    bx, by = slice(9, 20), slice(8, 17)
    pulse = GaussianPulse(f0=f11, fwidth=0.30 * f11, cutoff_sigmas=4.5)
    src = [PointSource2D(6, 6, pulse)]
    probe = [PointProbe2D("p", 22, 18)]

    def run_cav(delta_eps: float, n_steps: int) -> np.ndarray:
        eps = np.full((nx, ny), eps_bg, dtype=np.float64)
        eps[bx, by] = eps_bg + delta_eps
        sim = time_domain(grid, eps, src, sigma=sigma_e, monitors=probe)
        return sim.run(n_steps=n_steps).monitors["p"].values

    n_ref = 45000
    dp = 2e-3
    print("[Part A] Running reference MLX 2D high-Q cavity (Q ~ 160, 45,000 steps x 3)...")
    y0 = run_cav(0.0, n_ref)
    yp = run_cav(+dp, n_ref)
    ym = run_cav(-dp, n_ref)

    r_id = extrapolate_dft(
        y0[:12000], grid.dt, np.array([f11]), window_start_frac=0.5, decimate=8, sv_tol=1e-4, max_poles=12
    )
    if not r_id.used_extrapolation:
        raise RuntimeError(f"Unable to identify cavity resonance ({r_id.fallback_reason})")
    idx_dom = int(np.argmin(np.abs(r_id.frequencies - f11)))
    f_res = float(r_id.frequencies[idx_dom])
    q_meas = float(r_id.q_factors[idx_dom])
    tau = float(r_id.decay_taus[idx_dom])
    print(f"  Identified TM11: f_res={f_res:.5f}, Q_loaded={q_meas:.1f}, tau={tau:.2f} ({tau/grid.dt:.0f} steps/tau)")

    t_ref = np.arange(n_ref, dtype=np.float64) * grid.dt
    e_ref = np.exp(-2j * math.pi * f_res * t_ref) * grid.dt
    y_inf = complex(np.dot(e_ref, y0))
    dy_inf = complex(np.dot(e_ref, (yp - ym) / (2.0 * dp)))

    t_ratios = [0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.6]
    print(f"  Errors use a {n_ref:,}-step reference and central differences with dp={dp}.")
    rows = []
    for u in t_ratios:
        n_t = int(round(u * tau / grid.dt))
        e_t = e_ref[:n_t]
        y_t = complex(np.dot(e_t, y0[:n_t]))
        dy_t = complex(np.dot(e_t, (yp[:n_t] - ym[:n_t]) / (2.0 * dp)))

        err_s = abs(y_t - y_inf) / abs(y_inf)
        err_g_dir = abs(dy_t - dy_inf) / abs(dy_inf)

        win_frac = max(0.42, (2.2 * pulse.peak_time) / (n_t * grid.dt))
        win_frac = min(win_frac, 0.72)
        ep = extrapolate_dft(
            yp[:n_t], grid.dt, np.array([f_res]), window_start_frac=win_frac, decimate=6, sv_tol=1e-5, max_poles=14
        )
        em = extrapolate_dft(
            ym[:n_t], grid.dt, np.array([f_res]), window_start_frac=win_frac, decimate=6, sv_tol=1e-5, max_poles=14
        )
        if not (ep.used_extrapolation and em.used_extrapolation):
            raise RuntimeError(f"Direct-only fallback at {n_t} steps ({ep.fallback_reason}, {em.fallback_reason})")
        dy_ext = complex((ep.dft_completed[0, 0] - em.dft_completed[0, 0]) / (2.0 * dp))
        err_g_ext = abs(dy_ext - dy_inf) / abs(dy_inf)

        rows.append({
            "t_over_tau": u,
            "n_steps": n_t,
            "err_s_direct": round(float(err_s), 5),
            "err_grad_direct": round(float(err_g_dir), 5),
            "err_grad_extrap": round(float(err_g_ext), 5),
        })
        print(
            f"  T={u:3.1f}τ ({n_t:5d} steps) | S err={err_s*100:5.2f}% | "
            f"Direct dS/dp err={err_g_dir*100:6.2f}% | Extrap dS/dp err={err_g_ext*100:5.2f}%"
        )

    return {"f_res": f_res, "q_loaded": round(q_meas, 1), "tau": round(tau, 2), "rows": rows}


def experiment_b_dual_pole_filter_loop() -> dict:
    """Optimize a synthetic dual-pole ring-down with a three-frequency log-power loss.

    The infinite-time discrete objective has a numerical minimum near split 1.321.
    The 1-tau extrapolated loop finishes near 1.361. Evaluate the residual center
    dip using the infinite-time spectrum for each of the three final designs.
    """
    print("\n[Part B] Optimizing an analytical dual-pole model (Q = 400, 45 Adam iterations).")
    fc = 1.0
    wc = 2.0 * math.pi * fc
    q_loaded = 400.0
    alpha = wc / (2.0 * q_loaded)
    tau = 1.0 / alpha  # ~127.3
    dt = 0.05  # 20 samples / cycle

    # Three passband objective frequencies: center and ± one half-width
    freqs_obj = np.array([fc - alpha / (2.0 * math.pi), fc, fc + alpha / (2.0 * math.pi)], dtype=np.float64)
    freqs_sweep = np.linspace(fc - 4.0 * alpha / (2.0 * math.pi), fc + 4.0 * alpha / (2.0 * math.pi), 301)

    def synth_signal_and_dp(split_ratio: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
        """Exact time-domain impulse response y(t) and its exact derivative dy/d(split_ratio)."""
        delta = split_ratio * alpha
        t = np.arange(n_steps, dtype=np.float64) * dt
        # Two coupled poles with opposite residues: y(t) = Re( exp((-a + j(wc+d))t) - exp((-a + j(wc-d))t) )
        # = -2 * exp(-a*t) * sin(wc*t) * sin(delta*t)
        env = np.exp(-alpha * t)
        y = -2.0 * env * np.sin(wc * t) * np.sin(delta * t)
        dy_dsplit = -2.0 * env * np.sin(wc * t) * np.cos(delta * t) * (alpha * t)
        return y, dy_dsplit

    def exact_passband_db(split_ratio: float, freqs: np.ndarray) -> np.ndarray:
        """Exact infinite-time discrete DFT spectrum |S21(f)| in dB (normalized to its peak)."""
        delta = split_ratio * alpha
        z = np.exp(-2j * math.pi * freqs * dt)
        s_p = -alpha + 1j * (wc + delta)
        s_m = -alpha + 1j * (wc - delta)
        lp, lm = np.exp(s_p * dt), np.exp(s_m * dt)
        # y(t) = 0.5*(e^{s_p t} + e^{conj(s_p) t} - e^{s_m t} - e^{conj(s_m) t})
        s21 = 0.5 * dt * (
            1.0 / (1.0 - lp * z)
            + 1.0 / (1.0 - np.conj(lp) * z)
            - 1.0 / (1.0 - lm * z)
            - 1.0 / (1.0 - np.conj(lm) * z)
        )
        mag_sq = np.abs(s21) ** 2
        return 10.0 * np.log10(np.maximum(mag_sq, 1e-30) / np.max(mag_sq))

    def run_optimizer(t_mult: float, use_extrap: bool, n_iters: int = 45) -> tuple[list[float], float]:
        n_steps = int(round(t_mult * tau / dt))
        t_arr = np.arange(n_steps, dtype=np.float64) * dt
        exp_mat = np.exp(-2j * math.pi * freqs_obj[:, None] * t_arr[None, :]) * dt

        split = 0.65  # Start under-coupled
        lr = 0.12
        m_a, v_a = 0.0, 0.0
        traj = [split]

        for it in range(1, n_iters + 1):
            y, dy_ds = synth_signal_and_dp(split, n_steps)
            if not use_extrap:
                s_val = exp_mat @ y  # (3,)
                # Minimize J = -sum ln |S|^2 -> dJ/dS = -2 * S / |S|^2 (Wirtinger: dJ = Re(conj(g) dS))
                g_out = -2.0 * s_val / np.maximum(np.abs(s_val) ** 2, 1e-30)
                bar_y = np.real(exp_mat.conj().T @ g_out)
                grad = float(np.dot(bar_y, dy_ds))
            else:
                r = extrapolate_dft(
                    y, dt, freqs_obj, window_start_frac=0.35, decimate=4, sv_tol=1e-5, max_poles=6, polish=True
                )
                if not r.used_extrapolation:
                    raise RuntimeError(f"Filter fit fell back at iteration {it} ({r.fallback_reason})")
                s_val = r.dft_completed[:, 0]
                g_out = -2.0 * s_val / np.maximum(np.abs(s_val) ** 2, 1e-30)
                _, bar_y = extrapolate_dft_vjp(
                    y, dt, freqs_obj, g_out, window_start_frac=0.35, decimate=4, sv_tol=1e-5, max_poles=6, mode="implicit"
                )
                grad = float(np.dot(bar_y, dy_ds))

            # Adam descent on J
            m_a = 0.9 * m_a + 0.1 * grad
            v_a = 0.999 * v_a + 0.001 * (grad * grad)
            m_h = m_a / (1.0 - 0.9**it)
            v_h = v_a / (1.0 - 0.999**it)
            split = float(np.clip(split - lr * m_h / (math.sqrt(v_h) + 1e-8), 0.15, 4.0))
            traj.append(split)
        return traj, split

    traj_naive, split_naive = run_optimizer(t_mult=1.0, use_extrap=False)
    traj_extrap, split_extrap = run_optimizer(t_mult=1.0, use_extrap=True)
    traj_full, split_full = run_optimizer(t_mult=6.6, use_extrap=False)

    n_short = round(tau / dt)
    n_long = round(6.6 * tau / dt)
    print(f"  Samples per iteration {n_short:,} vs {n_long:,} (ratio {n_long / n_short:.1f}×).")
    print("  The synthetic loop does not measure FDTD wall-clock speed.")
    # Measure passband center dip (dB) on converged infinite-time spectrum
    pb_naive = exact_passband_db(split_naive, freqs_sweep)
    pb_extrap = exact_passband_db(split_extrap, freqs_sweep)
    pb_full = exact_passband_db(split_full, freqs_sweep)
    mid_idx = len(freqs_sweep) // 2

    print(
        f"  Naive truncated (1.0τ)   : δ/ᾱ = {split_naive:.3f} | center dip = {pb_naive[mid_idx]:.2f} dB\n"
        f"  Extrap implicit (1.0τ)   : δ/ᾱ = {split_extrap:.3f} | center dip = {pb_extrap[mid_idx]:.2f} dB\n"
        f"  Full-length ref (6.6τ)   : δ/ᾱ = {split_full:.3f} | center dip = {pb_full[mid_idx]:.2f} dB"
    )

    return {
        "split_naive_1tau": round(split_naive, 4),
        "split_extrap_1tau": round(split_extrap, 4),
        "split_full_6p6tau": round(split_full, 4),
        "center_dip_naive_db": round(float(pb_naive[mid_idx]), 2),
        "center_dip_extrap_db": round(float(pb_extrap[mid_idx]), 2),
        "center_dip_full_db": round(float(pb_full[mid_idx]), 2),
        "traj_naive": traj_naive,
        "traj_extrap": traj_extrap,
        "traj_full": traj_full,
        "detuning_hw": ((freqs_sweep - fc) * (2.0 * math.pi / alpha)).tolist(),
        "pb_naive_db": pb_naive.tolist(),
        "pb_extrap_db": pb_extrap.tolist(),
        "pb_full_db": pb_full.tolist(),
    }


def main() -> None:
    part_a = experiment_a_mlx_cavity_delayed_convergence()
    part_b = experiment_b_dual_pole_filter_loop()

    # Build 3-panel publication figure
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), dpi=160)

    # Panel A: Delayed convergence law on MLX 2D high-Q cavity
    ax0 = axes[0]
    u_curve = np.linspace(0.4, 7.2, 200)
    th_s, th_g = delayed_convergence_theory(u_curve)
    rows = part_a["rows"]
    us = [r["t_over_tau"] for r in rows]

    ax0.semilogy(u_curve, th_s, "--", color="#6b7280", lw=1.6, label=r"Theory $S$: $e^{-T/\tau}$")
    ax0.semilogy(u_curve, th_g, "--", color="#dc2626", lw=1.6, label=r"Theory $\partial S/\partial p$: $(1+T/\tau)e^{-T/\tau}$")
    ax0.semilogy(us, [r["err_s_direct"] for r in rows], "o", color="#6b7280", ms=5.5, label="MLX FDTD $S$ (direct)")
    ax0.semilogy(us, [r["err_grad_direct"] for r in rows], "^", color="#dc2626", ms=6.0, label=r"MLX FDTD $\partial S/\partial p$ (direct)")
    ax0.semilogy(us, [r["err_grad_extrap"] for r in rows], "s-", color="#111827", lw=2.0, ms=5.5, label="Extrapolated sensitivity (FD)")
    ax0.axhline(0.01, color="#2563eb", linestyle=":", lw=1.2)
    ax0.text(0.55, 0.0115, "1% error", color="#2563eb", fontsize=8, ha="left")
    ax0.set_xlim(0.3, 7.1)
    ax0.set_ylim(5e-5, 2.5)
    ax0.set_xlabel(r"Simulation Time $T / \tau$")
    ax0.set_ylabel("Relative error vs 45,000-step reference")
    ax0.set_title(f"(a) MLX cavity (Q={part_a['q_loaded']:.0f}) — finite differences", fontsize=10)
    ax0.grid(True, which="both", linestyle="--", alpha=0.28)
    ax0.legend(frameon=False, fontsize=7.4, loc="lower left", bbox_to_anchor=(0.0, 0.14))

    # Panel B: Dual-pole filter passband comparison
    ax1 = axes[1]
    det = np.array(part_b["detuning_hw"])
    ax1.plot(det, part_b["pb_full_db"], "-", color="#2563eb", lw=3.0, alpha=0.45, label=f"Full 6.6τ ref (dip {part_b['center_dip_full_db']:.2f} dB)")
    ax1.plot(det, part_b["pb_extrap_db"], "--", color="#111827", lw=2.0, label=f"Extrap 1.0τ (dip {part_b['center_dip_extrap_db']:.2f} dB)")
    ax1.plot(det, part_b["pb_naive_db"], "-", color="#dc2626", lw=2.0, label=f"Naive 1.0τ (dip {part_b['center_dip_naive_db']:.2f} dB)")
    ax1.set_xlim(-4.0, 4.0)
    ax1.set_ylim(-14.0, 0.8)
    ax1.set_xlabel(r"Detuning $(f - f_c) / \Delta f_{1/2}$")
    ax1.set_ylabel(r"Converged $|S_{21}(f)|$ (dB)")
    ax1.set_title("(b) Synthetic filter — infinite-time passband", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(frameon=False, fontsize=8.0, loc="lower center")

    # Panel C: In-the-loop coupling split trajectory
    ax2 = axes[2]
    iters = np.arange(len(part_b["traj_full"]))
    ax2.plot(iters, part_b["traj_full"], "-", color="#2563eb", lw=3.0, alpha=0.45, label=f"Full 6.6τ (δ/ᾱ={part_b['split_full_6p6tau']:.3f})")
    ax2.plot(iters, part_b["traj_extrap"], "--", color="#111827", lw=2.0, label=f"Extrap 1.0τ (δ/ᾱ={part_b['split_extrap_1tau']:.3f})")
    ax2.plot(iters, part_b["traj_naive"], "-", color="#dc2626", lw=2.0, label=f"Naive 1.0τ (δ/ᾱ={part_b['split_naive_1tau']:.3f})")
    ax2.axhline(1.321, color="#16a34a", linestyle=":", lw=1.2, label="Infinite-time minimum (1.321)")
    ax2.set_xlabel("Adam Iteration")
    ax2.set_ylabel(r"Normalized Pole Split $\delta / \bar{\alpha}$")
    ax2.set_title("(c) Synthetic optimization — 6.6× sample ratio", fontsize=10)
    ax2.set_ylim(0.5, 2.85)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(frameon=False, fontsize=7.6, loc="lower right", ncol=2, columnspacing=0.9)

    fig.tight_layout()
    out_png = ROOT / "docs" / "assets" / "phase4_highq_sensitivity.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)

    out_json = ROOT / "benchmarks" / "phase4_highq_extrap.json"
    summary_payload = {
        "part_a_mlx_cavity": part_a,
        "part_b_dual_pole_filter": {
            k: v for k, v in part_b.items() if not k.startswith(("traj_", "pb_", "detuning_"))
        },
    }
    out_json.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved JSON -> {out_json}")
    print(f"Saved PNG  -> {out_png}")


if __name__ == "__main__":
    main()
