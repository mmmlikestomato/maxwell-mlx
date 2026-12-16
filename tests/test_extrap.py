"""Rigorous Phase 4 tests: Matrix Pencil pole recovery, exact implicit-diff VJP, and MLX high-Q cavity law."""

from __future__ import annotations

import math

import numpy as np

from maxwell_mlx.core import GaussianPulse, PointProbe2D, PointSource2D, YeeGrid2D
from maxwell_mlx.extrap import (
    delayed_convergence_theory,
    extrapolate_dft,
    extrapolate_dft_vjp,
)
from maxwell_mlx.fdtd import FDTD2D


def test_matrix_pencil_recovers_coupled_two_pole_spectrum_from_short_record():
    """Recover exact two-pole resonant spectrum from only 0.25*tau of a ring-down signal."""
    dt = 0.02
    f1, q1 = 1.00, 1200.0
    f2, q2 = 1.008, 1000.0
    s1 = -(math.pi * f1 / q1) + 2j * math.pi * f1
    s2 = -(math.pi * f2 / q2) + 2j * math.pi * f2
    tau = 1.0 / min(-s1.real, -s2.real)  # ~382

    # Record only T = 0.25 * tau (~95.5 -> ~4775 steps; decimate=8 for fast SVD)
    t_short = 0.25 * tau
    n_steps = int(round(t_short / dt))
    t = np.arange(n_steps, dtype=np.float64) * dt
    y = np.real(1.2 * np.exp(s1 * t + 0.3j) - 0.9 * np.exp(s2 * t - 0.5j))

    freqs = np.linspace(0.99, 1.02, 25)
    # Analytical infinite-time continuous/discrete DFT of y(t)
    z = np.exp(-2j * math.pi * freqs * dt)
    lam1, lam2 = np.exp(s1 * dt), np.exp(s2 * dt)
    c1, c2 = 0.6 * np.exp(0.3j), -0.45 * np.exp(-0.5j)
    y_inf_exact = dt * (
        c1 / (1.0 - lam1 * z)
        + np.conj(c1) / (1.0 - np.conj(lam1) * z)
        + c2 / (1.0 - lam2 * z)
        + np.conj(c2) / (1.0 - np.conj(lam2) * z)
    )

    res = extrapolate_dft(y, dt, freqs, window_start_frac=0.2, decimate=8, sv_tol=1e-6, max_poles=6)
    rel_err_direct = np.linalg.norm(res.dft_direct[:, 0] - y_inf_exact) / np.linalg.norm(y_inf_exact)
    rel_err_extrap = np.linalg.norm(res.dft_completed[:, 0] - y_inf_exact) / np.linalg.norm(y_inf_exact)

    # At T = 0.25*tau, direct DFT has > 75% error, while Matrix Pencil recovers < 1e-5!
    assert rel_err_direct > 0.5
    assert rel_err_extrap < 1e-5, f"Extrapolated spectrum error too large: {rel_err_extrap:.3e}"


def test_implicit_diff_vjp_exact_on_noisy_weak_signal_and_beats_frozen():
    """Verify exact implicit-diff VJP matches central FD (< 1e-6) even with residual noise where frozen fails."""
    rng = np.random.default_rng(42)
    dt = 0.05
    f0, q0 = 0.65, 250.0
    s0 = -(math.pi * f0 / q0) + 2j * math.pi * f0
    n_steps = 400
    t = np.arange(n_steps, dtype=np.float64) * dt

    # Add realistic non-modeled weak background residual (e.g., weak-port transient/noise)
    # where the 1-term frozen derivative drops the 2nd-order curvature term!
    y = np.real(1.0 * np.exp(s0 * t + 0.2j)) + 0.03 * rng.standard_normal(n_steps)
    freqs = np.array([f0, f0 * 1.005], dtype=np.float64)

    def eval_obj(y_sig: np.ndarray, polish: bool) -> float:
        r = extrapolate_dft(y_sig, dt, freqs, window_start_frac=0.4, decimate=2, sv_tol=1e-2, max_poles=2, polish=polish)
        return float(np.sum(np.abs(r.dft_completed) ** 2))

    # 1. Compute exact implicit-diff VJP
    r_imp = extrapolate_dft(y, dt, freqs, window_start_frac=0.4, decimate=2, sv_tol=1e-2, max_poles=2, polish=True)
    _, bar_y_imp = extrapolate_dft_vjp(
        y, dt, freqs, 2.0 * r_imp.dft_completed, window_start_frac=0.4, decimate=2, sv_tol=1e-2, max_poles=2, mode="implicit"
    )
    # 2. Compute 1-term frozen-derivative baseline
    _, bar_y_frz = extrapolate_dft_vjp(
        y, dt, freqs, 2.0 * r_imp.dft_completed, window_start_frac=0.4, decimate=2, sv_tol=1e-2, max_poles=2, mode="frozen"
    )

    # Check directional derivative along 3 random perturbations against float64 central FD
    delta = 1e-5
    imp_errs, frz_errs = [], []
    for _ in range(3):
        d = rng.standard_normal(n_steps)
        d /= np.linalg.norm(d)
        fd = (eval_obj(y + delta * d, polish=True) - eval_obj(y - delta * d, polish=True)) / (2.0 * delta)
        imp_errs.append(abs(float(np.dot(bar_y_imp, d)) - fd) / abs(fd))
        frz_errs.append(abs(float(np.dot(bar_y_frz, d)) - fd) / abs(fd))

    assert max(imp_errs) < 1e-5, f"Implicit-diff VJP error too large: {imp_errs} (frozen={frz_errs})"
    # Exact implicit-diff VJP beats the 1-term frozen derivative by > 10,000x on noisy weak signals
    assert np.mean(imp_errs) < 1e-4 * np.mean(frz_errs)


def test_mlx_2d_highq_cavity_delayed_convergence_and_extrapolation():
    """Verify (1+T/tau)*exp(-T/tau) delayed sensitivity convergence on MLX 2D FDTD high-Q cavity."""
    # 2D lossy dielectric-filled PEC cavity (paralleling arXiv:2610.28496 Fig. 2b)
    dx = 0.05
    nx, ny = 29, 25  # Lx = 1.4, Ly = 1.2 -> f11 ~ 0.369, Q=200 -> tau = 172 (~5100 steps/tau)
    grid = YeeGrid2D(nx=nx, ny=ny, dx=dx, courant=0.95, npml_x=0, npml_y=0)
    eps_bg = 2.2
    f11 = (1.0 / (2.0 * math.sqrt(eps_bg))) * math.sqrt((1.0 / grid.lx) ** 2 + (1.0 / grid.ly) ** 2)
    q_target = 160.0
    omega0 = 2.0 * math.pi * f11
    sigma_e = eps_bg * omega0 / q_target

    # Central dielectric tuning block whose permittivity shifts TM11 resonance
    bx, by = slice(9, 20), slice(8, 17)
    pulse = GaussianPulse(f0=f11, fwidth=0.30 * f11, cutoff_sigmas=4.5)
    src = [PointSource2D(6, 6, pulse)]
    probe = [PointProbe2D("p", 22, 18)]

    def run_cavity(delta_eps: float, n_steps: int) -> np.ndarray:
        eps = np.full((nx, ny), eps_bg, dtype=np.float64)
        eps[bx, by] = eps_bg + delta_eps
        res = FDTD2D(grid, eps_r=eps, sigma_e=sigma_e, polarization="TMz").run(n_steps, src, probe)
        return res.probes["p"]

    # Reference converged run (~10.5*tau; tau ~ 138 -> ~4100 steps/tau, fast on M3!)
    n_ref = 42000
    dp = 2e-3
    y0_ref = run_cavity(0.0, n_ref)
    yp_ref = run_cavity(+dp, n_ref)
    ym_ref = run_cavity(-dp, n_ref)

    # Identify exact resonant frequency & tau from reference run
    r_id = extrapolate_dft(
        y0_ref[:12000], grid.dt, np.array([f11]), window_start_frac=0.5, decimate=8, sv_tol=1e-4, max_poles=12
    )
    idx_dom = int(np.argmin(np.abs(r_id.frequencies - f11)))
    f_res = float(r_id.frequencies[idx_dom])
    tau = float(r_id.decay_taus[idx_dom])

    t_ref = np.arange(n_ref, dtype=np.float64) * grid.dt
    e_ref = np.exp(-2j * math.pi * f_res * t_ref) * grid.dt
    y_inf = complex(np.dot(e_ref, y0_ref))
    dy_inf = complex(np.dot(e_ref, (yp_ref - ym_ref) / (2.0 * dp)))

    # Evaluate truncated direct DFT at T = 3.0 * tau:
    # Theory predicts |err_S| ~ exp(-3) = 4.98%, |err_grad| ~ 4*exp(-3) = 19.9% (~4x larger!)
    n_3tau = int(round(3.0 * tau / grid.dt))
    e_3 = e_ref[:n_3tau]
    y_3 = complex(np.dot(e_3, y0_ref[:n_3tau]))
    dy_3 = complex(np.dot(e_3, (yp_ref[:n_3tau] - ym_ref[:n_3tau]) / (2.0 * dp)))

    err_s_3 = abs(y_3 - y_inf) / abs(y_inf)
    err_g_3 = abs(dy_3 - dy_inf) / abs(dy_inf)
    th_s, th_g = delayed_convergence_theory(3.0)

    # Sensitivity error must be substantially larger than S error (~3-5x) and match theory!
    assert err_g_3 > 2.5 * err_s_3
    assert abs(err_g_3 - float(th_g)) / float(th_g) < 0.20

    # Now extrapolate from a MUCH SHORTER run T = 0.8 * tau (~8x shorter than 6.6*tau!)
    n_short = int(round(0.8 * tau / grid.dt))
    win_frac = max(0.45, (2.2 * pulse.peak_time) / (n_short * grid.dt))
    ep = extrapolate_dft(
        yp_ref[:n_short], grid.dt, np.array([f_res]), window_start_frac=win_frac, decimate=6, sv_tol=1e-5, max_poles=14
    )
    em = extrapolate_dft(
        ym_ref[:n_short], grid.dt, np.array([f_res]), window_start_frac=win_frac, decimate=6, sv_tol=1e-5, max_poles=14
    )
    dy_extrap = complex((ep.dft_completed[0, 0] - em.dft_completed[0, 0]) / (2.0 * dp))
    err_g_extrap = abs(dy_extrap - dy_inf) / abs(dy_inf)

    assert err_g_extrap < 0.015, (
        f"Extrapolated sensitivity error at T=0.8*tau too large: {err_g_extrap*100:.2f}% (expected < 1.5%)"
    )
