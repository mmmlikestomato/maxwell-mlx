"""Rigorous Phase 4 tests: Matrix Pencil pole recovery, exact implicit-diff VJP, and MLX high-Q cavity law."""

from __future__ import annotations

import math

import numpy as np
import pytest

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


@pytest.fixture(scope="module")
def polished_errors():
    """Compare derivatives on identical fitted poles, residues and output cotangent."""
    rng = np.random.default_rng(42)
    dt, f0 = 0.05, 0.65
    t = np.arange(400) * dt
    y = np.exp((-np.pi * f0 / 250 + 2j * np.pi * f0) * t + 0.2j).real
    y = y + 0.03 * rng.standard_normal(t.size)
    freqs = np.array([f0, f0 * 1.005])
    opts = dict(window_start_frac=0.4, decimate=2, sv_tol=1e-2, max_poles=2, polish=True)
    fit = extrapolate_dft(y, dt, freqs, **opts)
    assert fit.used_extrapolation and fit.retained_rank == 2

    def objective(signal):
        result = extrapolate_dft(signal, dt, freqs, **opts)
        assert result.retained_rank == fit.retained_rank
        return np.sum(np.abs(result.dft_completed) ** 2)

    gradients = {}
    for mode in ("implicit", "frozen"):
        result, gradients[mode] = extrapolate_dft_vjp(
            y, dt, freqs, 2 * fit.dft_completed, mode=mode, **opts
        )
        for field in ("lambdas", "residues", "dft_completed"):
            np.testing.assert_array_equal(getattr(result, field), getattr(fit, field))

    h = 1e-5
    errors = {mode: [] for mode in gradients}
    for _ in range(3):
        direction = rng.standard_normal(t.size)
        direction /= np.linalg.norm(direction)
        fd = (objective(y + h * direction) - objective(y - h * direction)) / (2 * h)
        for mode, gradient in gradients.items():
            errors[mode].append(abs(gradient @ direction / fd - 1))
    return errors


def test_implicit_vjp_matches_polished_objective_fd(polished_errors):
    assert max(polished_errors["implicit"]) < 1e-5


def test_implicit_vjp_beats_frozen_on_identical_fit(polished_errors):
    # The measured ratio depends on the FD step. Require a clear margin, not a quoted ratio.
    assert 100 * np.mean(polished_errors["implicit"]) < np.mean(polished_errors["frozen"])


@pytest.mark.parametrize("case", ["dc", "zero", "undamped", "nondecay", "short"])
def test_direct_only_forward_and_transpose(case):
    dt = 0.05
    t = np.arange(5 if case == "short" else 128) * dt
    wave = np.cos(2 * np.pi * 0.65 * t)
    y = {
        "dc": np.ones_like(t),
        "zero": np.zeros_like(t),
        "undamped": wave,
        "nondecay": np.exp(1e-5 * t) * wave,
        "short": wave,
    }[case]
    reason = {"zero": "zero_signal", "short": "window_too_short"}.get(case, "unresolved_decay")
    freqs = np.array([0.0, 0.65])
    seed = np.array([0.3 + 0.7j, -0.5 + 0.2j])
    dft = dt * np.exp(-2j * np.pi * freqs[:, None] * t)
    forward = extrapolate_dft(y, dt, freqs)
    for mode in ("implicit", "frozen"):
        result, grad = extrapolate_dft_vjp(y, dt, freqs, seed, mode=mode)
        for r in (forward, result):
            assert not r.used_extrapolation and r.fallback_reason == reason
            assert r.retained_rank == len(r.lambdas) == 0
            assert np.isposinf(r.min_window_decay_observed)
            assert r.hessian_cond is None and r.stationarity_grad_norm is None
            np.testing.assert_array_equal(r.dft_tail, np.zeros_like(r.dft_direct))
            np.testing.assert_array_equal(r.dft_completed, r.dft_direct)
            np.testing.assert_allclose(r.dft_direct[:, 0], dft @ y, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(grad, (dft.conj().T @ seed).real, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize(
    "damping, separation",
    [(1e-3, None), (1e-4, None), (1e-5, None), (1e-7, None), (0.01, 0.0004), (0.01, 0.0001)],
)
def test_resolved_pole_sensitivity(damping, separation):
    """Move the first cosine's frequency while keeping the probe and second mode fixed."""
    dt, f, phase = 0.05, 0.65, 0.21
    t = np.arange(400) * dt
    pole = np.exp((-damping + 2j * np.pi * f) * t + 1j * phase)
    y = pole.real.copy()
    dy = (2j * np.pi * t * pole).real
    paired = separation is not None
    if paired:
        y += 0.7 * np.exp((-damping + 2j * np.pi * (f + separation)) * t + 1j * phase).real

    # Differentiate both signed-frequency geometric series for Im(DFT).
    signs = np.array([1, -1])
    z = np.exp(dt * (-damping + 2j * np.pi * (signs * f - f)))
    c = 0.5 * dt * np.exp(1j * signs * phase)
    exact = (c * (2j * np.pi * dt) * signs * z / (1 - z) ** 2).sum().imag
    rank = 4 if paired else 2
    opts = dict(window_start_frac=0.4, sv_tol=1e-10 if paired else 1e-5, max_poles=rank)
    freqs = np.array([f])
    r, g = extrapolate_dft_vjp(y, dt, freqs, np.array([1j]), mode="implicit", **opts)
    assert r.used_extrapolation and r.fallback_reason is None
    assert r.retained_rank == len(r.lambdas) == rank
    assert 1e-8 <= r.min_window_decay_observed < np.inf
    assert 1 <= r.hessian_cond < np.inf
    assert 0 <= r.stationarity_grad_norm < np.inf
    assert abs(g @ dy / exact - 1) < (1e-4 if paired else 1e-7)
    if paired:
        h = 1e-7
        plus = extrapolate_dft(y + h * dy, dt, freqs, **opts)
        minus = extrapolate_dft(y - h * dy, dt, freqs, **opts)
        assert plus.retained_rank == minus.retained_rank == rank
        fd = (plus.dft_completed - minus.dft_completed)[0, 0].imag / (2 * h)
        assert abs(g @ dy / fd - 1) < 1e-4


@pytest.mark.parametrize("noise", [0.001, 0.01, 0.1, 0.3])
def test_noisy_fit_local_vjp(noise):
    """Keep the noise realization fixed when differentiating the fitted spectrum."""
    dt, f = 0.05, 0.65
    t = np.arange(400) * dt
    pole = np.exp((-0.01 + 2j * np.pi * f) * t + 0.21j)
    y = pole.real + noise * np.random.default_rng(42).standard_normal(t.size)
    dy = (2j * np.pi * t * pole).real
    freqs = np.array([f])
    opts = dict(window_start_frac=0.4, max_poles=2, sv_tol=1e-5, polish=True)
    result, grad = extrapolate_dft_vjp(y, dt, freqs, np.array([1j]), **opts)
    h = 1e-7
    plus = extrapolate_dft(y + h * dy, dt, freqs, **opts)
    minus = extrapolate_dft(y - h * dy, dt, freqs, **opts)
    assert result.retained_rank == plus.retained_rank == minus.retained_rank == 2
    fd = (plus.dft_completed - minus.dft_completed)[0, 0].imag / (2 * h)
    assert abs(grad @ dy / fd - 1) < 1e-4


@pytest.mark.parametrize(
    "case, exception, message",
    [
        ("imaginary", TypeError, "real-valued"),
        ("invalid_mode", ValueError, "mode"),
        ("negative_window", ValueError, "window_start_frac"),
        ("empty_window", ValueError, "window_start_frac"),
        ("negative_dt", ValueError, "dt"),
        ("wrong_channels", ValueError, "cotangent"),
        ("wrong_freqs", ValueError, "cotangent"),
    ],
)
@pytest.mark.filterwarnings("error")
def test_extrapolation_rejects_invalid_input_without_warning(case, exception, message):
    t = np.arange(128) * 0.05
    y = np.exp(-0.05 * t) * np.cos(2 * np.pi * 0.65 * t)
    dt = -0.05 if case == "negative_dt" else 0.05
    freqs = np.array([0.65])
    seed = np.ones(2 if case == "wrong_freqs" else 1)
    opts = {}
    if case == "imaginary":
        y = 1j * y
    elif case == "wrong_channels":
        y = np.column_stack([y, 2 * y])
    elif case == "invalid_mode":
        opts["mode"] = "typo"
    elif case in ("negative_window", "empty_window"):
        opts["window_start_frac"] = -1.0 if case == "negative_window" else 1.0

    if case in ("imaginary", "negative_window", "empty_window", "negative_dt"):
        with pytest.raises(exception, match=message):
            extrapolate_dft(y, dt, freqs, **opts)
    with pytest.raises(exception, match=message):
        extrapolate_dft_vjp(y, dt, freqs, seed, **opts)


def test_mlx_2d_highq_cavity_delayed_convergence_and_extrapolation():
    """Verify (1+T/tau)*exp(-T/tau) delayed sensitivity convergence on MLX 2D FDTD high-Q cavity."""
    # 2D lossy dielectric-filled PEC cavity (paralleling arXiv:2610.28496 Fig. 2b)
    dx = 0.05
    nx, ny = 29, 25  # Lx = 1.4, Ly = 1.2 -> f11 ~ 0.369, Q=160 -> tau = 137.66 (~4099 steps/tau)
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
    assert r_id.used_extrapolation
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
    assert ep.used_extrapolation and em.used_extrapolation
    dy_extrap = complex((ep.dft_completed[0, 0] - em.dft_completed[0, 0]) / (2.0 * dp))
    err_g_extrap = abs(dy_extrap - dy_inf) / abs(dy_inf)

    assert err_g_extrap < 0.015, (
        f"Extrapolated sensitivity error at T=0.8*tau too large: {err_g_extrap*100:.2f}% (expected < 1.5%)"
    )
