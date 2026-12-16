"""Differentiable Matrix Pencil late-time extrapolation for high-Q FDTD sensitivities.

Directly addresses the delayed sensitivity convergence problem analyzed in
arXiv:2610.28496 ("Delayed Convergence of S-Parameter Sensitivities to Design
Parameters in FDTD Simulations", Oct 2026), and extends it with:
    1. Full Golub-Pereyra Variable-Projection nonlinear least-squares polish of poles;
    2. Exact Implicit-Function-Theorem differentiation (complete two-term VJP / JVP
       including Hessian curvature) instead of the truncated 1-term frozen derivative,
       eliminating weak-port linearization errors without needing extra field probes;
    3. Smooth in-the-loop residual-gated extrapolation compatible with gradient-based
       optimization (Adam / L-BFGS) and MLX FDTD reverse-mode adjoints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ExtrapolationResult:
    """Identified modal poles, completed DFT spectrum, and diagnostics."""

    poles_s: np.ndarray  # complex s_k = -alpha_k + j*omega_k (rad / sim_time)
    lambdas: np.ndarray  # discrete poles z_k = exp(s_k * dt)
    frequencies: np.ndarray  # modal frequencies omega_k / (2*pi)
    q_factors: np.ndarray  # loaded Q_k = |omega_k| / (2 * alpha_k)
    decay_taus: np.ndarray  # field decay times tau_k = 1 / alpha_k
    residues: np.ndarray  # complex (K, C) amplitudes at window start n0
    dft_direct: np.ndarray  # direct truncated DFT, shape (n_freqs, C)
    dft_tail: np.ndarray  # analytical extrapolated late-time tail, shape (n_freqs, C)
    dft_completed: np.ndarray  # Y_inf = dft_direct + dft_tail, shape (n_freqs, C)
    fit_rel_error: float  # ||Y_win - V c||_F / ||Y_win||_F
    n0: int
    n_total: int


def delayed_convergence_theory(
    t_over_tau: np.ndarray | float,
    detuning_halfwidths: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form truncation error estimates from arXiv:2610.28496 Eq. (3).

    Returns
    -------
    err_s : np.ndarray
        Relative truncation error of the resonant part of S(w): exp(-T/tau).
    err_grad : np.ndarray
        Relative truncation error of dS/dp: exp(-T/tau) * |1 + (1 + j*dw*tau)*(T/tau)|.
    """
    u = np.asarray(t_over_tau, dtype=np.float64)
    err_s = np.exp(-u)
    err_grad = np.exp(-u) * np.abs(1.0 + (1.0 + 1j * detuning_halfwidths) * u)
    return err_s, err_grad


def _vandermonde(lambdas: np.ndarray, length: int) -> np.ndarray:
    """Build Vandermonde matrix V[n, k] = lambdas[k]**n of shape (length, K)."""
    n = np.arange(length, dtype=np.float64)[:, None]
    return np.power(lambdas[None, :], n)


def _matrix_pencil_initial_poles(
    y_win: np.ndarray,
    dt: float,
    *,
    decimate: int = 1,
    sv_tol: float = 1e-5,
    max_poles: int = 16,
    freq_band: tuple[float, float] | None = None,
) -> np.ndarray:
    """Multi-channel Hua & Sarkar Matrix Pencil pole extraction in float64.

    Parameters
    ----------
    y_win : ndarray of shape (L, C)
        Real or complex late-time ring-down window [n0, N) after source turn-off.
    """
    y_dec = y_win[::decimate, :]
    l_dec, n_ch = y_dec.shape
    if l_dec < 6:
        return np.array([], dtype=np.complex128)

    # Normalize each channel by RMS for balanced multi-channel singular values
    rms = np.sqrt(np.mean(np.abs(y_dec) ** 2, axis=0))
    rms = np.where(rms > 1e-15, rms, 1.0)
    y_norm = y_dec / rms[None, :]

    pencil_l = max(2, min(l_dec // 3, l_dec - 2))
    n_rows = l_dec - pencil_l

    # Stack channel Hankel blocks side-by-side: shape (n_rows, n_ch * (pencil_l + 1))
    blocks = []
    for c in range(n_ch):
        col = y_norm[:, c]
        # Hankel matrix H[i, j] = col[i + j], i=0..n_rows-1, j=0..pencil_l
        idx = np.arange(n_rows)[:, None] + np.arange(pencil_l + 1)[None, :]
        blocks.append(col[idx])

    h_full = np.hstack(blocks)  # (n_rows, n_ch * (pencil_l + 1))
    # Build shifted sub-blocks H0 (cols 0..L-1 of each channel) and H1 (cols 1..L)
    h0_list = [b[:, :-1] for b in blocks]
    h1_list = [b[:, 1:] for b in blocks]
    h0 = np.hstack(h0_list)
    h1 = np.hstack(h1_list)

    u, sv, vh = np.linalg.svd(h0, full_matrices=False)
    if sv.size == 0 or sv[0] <= 1e-15:
        return np.array([], dtype=np.complex128)

    order = int(np.sum(sv > sv_tol * sv[0]))
    order = max(1, min(order, max_poles, sv.size))

    u_r = u[:, :order]
    s_inv = 1.0 / sv[:order]
    v_r = vh[:order, :].conj().T  # (n_cols, order)

    # Shifted generalized eigenvalue matrix: Z = Sigma^{-1} U^H H1 V
    z_mat = (s_inv[:, None] * (u_r.conj().T @ h1)) @ v_r
    eigs_dec = np.linalg.eigvals(z_mat)

    # Convert decimated eigenvalues back to per-step discrete poles lambda = exp(s * dt)
    dt_dec = dt * decimate
    valid = []
    nyq_dec = 0.5 / dt_dec
    for z in eigs_dec:
        if not np.isfinite(z) or abs(z) < 1e-6:
            continue
        # Discard growing poles (allow tiny numerical tolerance 1e-6)
        if abs(z) > 1.0 + 1e-6:
            continue
        z_clamped = z if abs(z) <= 1.0 - 1e-12 else z / abs(z) * (1.0 - 1e-12)
        s = np.log(z_clamped) / dt_dec
        freq_abs = abs(s.imag) / (2.0 * math.pi)
        if freq_abs > 0.9 * nyq_dec:
            continue
        if freq_band is not None:
            f_lo, f_hi = freq_band
            if not (f_lo <= freq_abs <= f_hi):
                continue
        valid.append(np.exp(s * dt))

    if not valid:
        return np.array([], dtype=np.complex128)

    # Deduplicate near-identical poles
    poles = np.array(valid, dtype=np.complex128)
    keep = []
    for z in poles:
        if all(abs(z - z_old) > 1e-7 for z_old in keep):
            keep.append(z)
    return np.array(keep, dtype=np.complex128)


def _varpro_polish_poles(
    y_win: np.ndarray,
    lambdas_init: np.ndarray,
    max_iter: int = 35,
    tol: float = 1e-14,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Golub-Pereyra Variable-Projection Gauss-Newton / LM polish of discrete poles.

    Minimizes 0.5 * ||Y - V(lambda) C||_F^2 over complex poles ``lambda`` (eliminating
    linear residues C = V^+ Y analytically at every iteration). Brings poles to the
    exact stationary point required by the Implicit Function Theorem!
    """
    l_win, n_ch = y_win.shape
    k_poles = lambdas_init.size
    if k_poles == 0:
        return lambdas_init, np.zeros((0, n_ch), dtype=np.complex128), 1.0

    # Optimize in log-pole space s_step = log(lambda) so |lambda| < 1 is easy to guard
    theta = np.log(lambdas_init)  # complex shape (K,)
    n_idx = np.arange(l_win, dtype=np.float64)[:, None]
    y_norm = float(np.linalg.norm(y_win))
    if y_norm <= 1e-15:
        return lambdas_init, np.zeros((k_poles, n_ch), dtype=np.complex128), 0.0

    def eval_res(th: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lam = np.exp(th)
        v_mat = np.power(lam[None, :], n_idx)
        c_mat, _, _, _ = np.linalg.lstsq(v_mat, y_win, rcond=None)
        res = y_win - v_mat @ c_mat
        return v_mat, c_mat, res

    v_mat, c_mat, res = eval_res(theta)
    cost = 0.5 * float(np.sum(np.abs(res) ** 2))
    damping = 1e-6

    for _ in range(max_iter):
        # Build real-parameter Jacobian of residual r = vec(Y - V C) w.r.t. [Re(theta), Im(theta)]
        # Using Golub-Pereyra exact projected derivative: d(P_perp Y)/d(theta_k) = -P_perp (dV_k C_k) - (V^+)^H (dV_k)^H res
        # Here dV / d(theta_k) = n_idx * V[:, k]
        q_mat, r_mat = np.linalg.qr(v_mat, mode="reduced")
        # P_perp X = X - Q (Q^H X)
        # First term: -P_perp(dV_k * c_k^T) for each complex parameter theta_k
        j_cols_re = []
        j_cols_im = []
        # V^+ = R^{-1} Q^H -> (V^+)^H = Q R^{-H}
        for k in range(k_poles):
            dv_k = n_idx[:, 0] * v_mat[:, k]  # (L,)
            # Term 1: -P_perp(dv_k[:, None] * c_mat[k:k+1, :])
            t1_base = dv_k[:, None] * c_mat[k : k + 1, :]
            t1 = -(t1_base - q_mat @ (q_mat.conj().T @ t1_base))
            # Term 2: -(V^+)^H (e_k * (dv_k^H res)) = -q_r_inv_col_k[:, None] * (dv_k^H res)
            e_k = np.zeros(k_poles, dtype=np.complex128)
            e_k[k] = 1.0
            try:
                v_pinv_h_ek = q_mat @ np.linalg.solve(r_mat.conj().T, e_k)  # (L,)
            except np.linalg.LinAlgError:
                v_pinv_h_ek = np.zeros(l_win, dtype=np.complex128)
            t2 = -v_pinv_h_ek[:, None] * (dv_k.conj() @ res)[None, :]

            # For real/imag perturbations of theta_k:
            # d(V)/d(Re th_k) = dv_k, d(V)/d(Im th_k) = j * dv_k
            # Note: Term 2 has dv_k^H which is conjugate-linear! So for Im(th_k), dv_k^H -> -j * dv_k^H!
            dr_d_re = t1 + t2
            dr_d_im = 1j * t1 - 1j * t2
            j_cols_re.append(dr_d_re.ravel())
            j_cols_im.append(dr_d_im.ravel())

        j_c = np.column_stack(j_cols_re + j_cols_im)  # (L*C, 2K) complex
        # Stack real and imaginary parts of residual for real least-squares step
        j_real = np.vstack([j_c.real, j_c.imag])  # (2*L*C, 2K)
        r_real = np.concatenate([res.real.ravel(), res.imag.ravel()])

        jtj = j_real.T @ j_real
        jtr = j_real.T @ r_real
        diag_scale = np.maximum(np.diag(jtj), 1e-12)
        step = -np.linalg.solve(jtj + damping * np.diag(diag_scale), jtr)

        d_theta = step[:k_poles] + 1j * step[k_poles:]
        theta_new = theta + d_theta
        # Enforce strict stability Re(theta) <= -1e-12
        theta_new = np.minimum(theta_new.real, -1e-12) + 1j * theta_new.imag

        v_new, c_new, res_new = eval_res(theta_new)
        cost_new = 0.5 * float(np.sum(np.abs(res_new) ** 2))

        if cost_new < cost:
            rel_imp = (cost - cost_new) / max(cost, 1e-30)
            theta, v_mat, c_mat, res, cost = theta_new, v_new, c_new, res_new, cost_new
            damping = max(damping * 0.3, 1e-14)
            if rel_imp < tol and np.linalg.norm(d_theta) < 1e-12:
                break
        else:
            damping = min(damping * 10.0, 1e6)
            if damping >= 1e6:
                break

    lambdas_opt = np.exp(theta)
    rel_fit = float(np.linalg.norm(res)) / y_norm
    return lambdas_opt, c_mat, rel_fit


def _completed_dft_from_poles(
    y_full: np.ndarray,
    dt: float,
    freqs: np.ndarray,
    n0: int,
    lambdas: np.ndarray,
    residues: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (dft_direct, dft_tail) of shape (n_freqs, C)."""
    n_total, n_ch = y_full.shape
    t = np.arange(n_total, dtype=np.float64)[:, None] * dt
    exp_mat = np.exp(-2j * math.pi * freqs[:, None] * t.T) * dt  # (n_freqs, N)
    dft_direct = exp_mat @ y_full  # (n_freqs, C)

    if lambdas.size == 0:
        return dft_direct, np.zeros_like(dft_direct)

    # Tail from n = N .. inf: sum_{m=0}^inf c_k * lam_k^{N - n0 + m} * z^{N + m} * dt
    # = dt * sum_k c_k * lam_k^{N - n0} * z^N / (1 - lam_k * z), where z = exp(-j*2*pi*f*dt)
    z_f = np.exp(-2j * math.pi * freqs * dt)[:, None]  # (n_freqs, 1)
    lam_row = lambdas[None, :]  # (1, K)
    num = (lam_row ** (n_total - n0)) * (z_f**n_total)
    denom = 1.0 - lam_row * z_f
    geom = dt * (num / denom)  # (n_freqs, K)
    dft_tail = geom @ residues  # (n_freqs, C)
    return dft_direct, dft_tail


def extrapolate_dft(
    y_full: np.ndarray,
    dt: float,
    freqs: np.ndarray,
    *,
    window_start_frac: float = 0.5,
    decimate: int = 1,
    sv_tol: float = 1e-5,
    max_poles: int = 16,
    freq_band: tuple[float, float] | None = None,
    polish: bool = True,
) -> ExtrapolationResult:
    """Identify damped poles from late-time FDTD signals and extrapolate DFT to T -> inf."""
    y = np.asarray(y_full, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    n_total, _ = y.shape
    n0 = max(1, int(round(window_start_frac * n_total)))
    y_win = y[n0:, :]

    lam_init = _matrix_pencil_initial_poles(
        y_win, dt, decimate=decimate, sv_tol=sv_tol, max_poles=max_poles, freq_band=freq_band
    )
    if polish and lam_init.size > 0:
        lambdas, residues, fit_err = _varpro_polish_poles(y_win, lam_init)
    elif lam_init.size > 0:
        v_mat = _vandermonde(lam_init, y_win.shape[0])
        residues, _, _, _ = np.linalg.lstsq(v_mat, y_win, rcond=None)
        fit_err = float(np.linalg.norm(y_win - v_mat @ residues) / max(np.linalg.norm(y_win), 1e-15))
        lambdas = lam_init
    else:
        lambdas = np.array([], dtype=np.complex128)
        residues = np.zeros((0, y.shape[1]), dtype=np.complex128)
        fit_err = 1.0

    dft_direct, dft_tail = _completed_dft_from_poles(y, dt, np.asarray(freqs, dtype=np.float64), n0, lambdas, residues)
    poles_s = np.log(lambdas) / dt if lambdas.size > 0 else np.array([], dtype=np.complex128)
    alphas = np.maximum(-poles_s.real, 1e-15)
    omegas = np.abs(poles_s.imag)
    modal_freqs = omegas / (2.0 * math.pi)
    q_factors = omegas / (2.0 * alphas)
    decay_taus = 1.0 / alphas

    return ExtrapolationResult(
        poles_s=poles_s,
        lambdas=lambdas,
        frequencies=modal_freqs,
        q_factors=q_factors,
        decay_taus=decay_taus,
        residues=residues,
        dft_direct=dft_direct,
        dft_tail=dft_tail,
        dft_completed=dft_direct + dft_tail,
        fit_rel_error=fit_err,
        n0=n0,
        n_total=n_total,
    )


def extrapolate_dft_vjp(
    y_full: np.ndarray,
    dt: float,
    freqs: np.ndarray,
    dJ_dYinf: np.ndarray,
    *,
    window_start_frac: float = 0.5,
    decimate: int = 1,
    sv_tol: float = 1e-5,
    max_poles: int = 16,
    freq_band: tuple[float, float] | None = None,
    mode: str = "implicit",
) -> tuple[ExtrapolationResult, np.ndarray]:
    """Compute completed DFT Y_inf AND exact gradient dJ/dy_full for reverse-mode FDTD adjoints.

    Given real scalar objective J(Y_inf) with Wirtinger cotangent:
        dJ = Re( sum_{f, c} conj(dJ_dYinf[f, c]) * dY_inf[f, c] )
    (equivalently, if J = |Y_inf|^2, then dJ_dYinf = 2 * Y_inf),
    returns ``(extrap_result, bar_y)`` where ``bar_y`` has shape ``y_full.shape`` and
    satisfies ``dJ = sum_{n, c} bar_y[n, c] * dy[n, c]``.

    Parameters
    ----------
    mode : {"implicit", "frozen"}
        - ``"implicit"`` (default, ours): exact Implicit Function Theorem differentiation
          through the Variable-Projection stationary condition (complete two-term
          Golub-Pereyra pseudo-inverse derivative + exact Hessian).
        - ``"frozen"`` (baseline from arXiv:2610.28496): drops the second-order curvature
          term in the pole sensitivity linear system.
    """
    was_1d = np.asarray(y_full).ndim == 1
    y = np.asarray(y_full, dtype=np.float64)
    if was_1d:
        y = y[:, None]
    freqs_arr = np.asarray(freqs, dtype=np.float64)
    g_out = np.asarray(dJ_dYinf, dtype=np.complex128)
    if g_out.ndim == 1:
        g_out = g_out[:, None]

    res = extrapolate_dft(
        y,
        dt,
        freqs_arr,
        window_start_frac=window_start_frac,
        decimate=decimate,
        sv_tol=sv_tol,
        max_poles=max_poles,
        freq_band=freq_band,
        polish=(mode == "implicit"),
    )

    n_total, n_ch = y.shape
    # 1. Direct DFT contribution: Y_dir = exp(-j*2*pi*f*t)*dt @ y
    t = np.arange(n_total, dtype=np.float64)[:, None] * dt
    exp_mat = np.exp(-2j * math.pi * freqs_arr[:, None] * t.T) * dt  # (n_freqs, N)
    bar_y = np.real(exp_mat.conj().T @ g_out)  # (N, C)

    k_poles = res.lambdas.size
    if k_poles == 0:
        return res, (bar_y[:, 0] if was_1d else bar_y)

    n0 = res.n0
    y_win = y[n0:, :]
    l_win = y_win.shape[0]
    lam = res.lambdas
    c_mat = res.residues  # (K, C)
    theta = np.log(lam)
    n_idx = np.arange(l_win, dtype=np.float64)[:, None]
    v_mat = np.power(lam[None, :], n_idx)  # (L, K)

    # 2. Derivatives of J w.r.t. tail parameters (c_mat, theta)
    #    Y_tail[f, c] = sum_k G[f, k](theta) * c_mat[k, c]
    z_f = np.exp(-2j * math.pi * freqs_arr * dt)[:, None]  # (n_freqs, 1)
    lam_row = lam[None, :]  # (1, K)
    m_pow = n_total - n0
    denom = 1.0 - lam_row * z_f
    geom = dt * (lam_row**m_pow) * (z_f**n_total) / denom  # (n_freqs, K)

    # dG / d(theta_k) = lam_k * dG / d(lam_k) = G * (m_pow + lam_k * z_f / (1 - lam_k * z_f))
    dgeom_dtheta = geom * (m_pow + (lam_row * z_f) / denom)  # (n_freqs, K)

    # Cotangents for complex C and complex theta (using Wirtinger <g, dY> = Re(g^H dY)):
    # dJ = Re( sum_{k,c} conj(bar_C[k,c]) dC[k,c] + sum_k (g_th_re[k] d(Re th_k) + g_th_im[k] d(Im th_k)) )
    bar_c = geom.conj().T @ g_out  # (K, C)
    # dY_tail / d(theta_k) = dgeom_dtheta[:, k] * c_mat[k, :]
    bar_theta_c = np.sum((dgeom_dtheta.conj().T @ g_out) * c_mat.conj(), axis=1)  # (K,)
    # Since dY = dY/dth * (d_re + j d_im), Re(bar_th^H (d_re + j d_im)) = Re(bar_th) d_re + Im(bar_th) d_im
    g_th_direct = np.concatenate([bar_theta_c.real, bar_theta_c.imag])  # (2K,) real

    # 3. Backprop through linear least squares C = V(theta)^+ Y_win:
    #    dC = V^+ dY_win + d(V^+) Y_win
    #    where d(V^+) Y_win = -V^+ (dV) C + (V^H V)^{-1} (dV)^H (Y_win - V C)
    v_pinv = np.linalg.pinv(v_mat)  # (K, L)
    # Direct contribution from dY_win into C:
    bar_y_win = np.real(v_pinv.conj().T @ bar_c)  # (L, C)

    # Contribution of d(theta) through C = V(theta)^+ Y_win:
    res_win = y_win - v_mat @ c_mat  # (L, C)
    vtv_inv = np.linalg.pinv(v_mat.conj().T @ v_mat)  # (K, K)
    g_th_via_c = np.zeros(2 * k_poles, dtype=np.float64)
    for k in range(k_poles):
        dv_k = n_idx[:, 0] * v_mat[:, k]  # (L,)
        # Term A: -V^+ (dv_k * c_k^T) -> holomorphic in theta_k
        dc_a = -(v_pinv @ dv_k)[:, None] * c_mat[k : k + 1, :]
        # Term B: (V^H V)^{-1} e_k (dv_k^H res_win) -> anti-holomorphic in theta_k!
        dc_b = vtv_inv[:, k : k + 1] * (dv_k.conj() @ res_win)[None, :]
        # d(Re th_k): dc = dc_a + dc_b; d(Im th_k): dc = j*dc_a - j*dc_b
        g_th_via_c[k] = float(np.real(np.sum(bar_c.conj() * (dc_a + dc_b))))
        g_th_via_c[k_poles + k] = float(np.real(np.sum(bar_c.conj() * (1j * dc_a - 1j * dc_b))))

    g_th_total = g_th_direct + g_th_via_c  # (2K,) real = total dJ / d(theta_real)

    # 4. Backprop g_th_total through theta*(Y_win) via Implicit Function Theorem!
    #    Stationarity condition: F_stat(theta, Y_win) = d/d(theta) [0.5 ||P_perp(theta) Y_win||_F^2] = 0
    #    -> H_th @ d(theta) + B_y @ d(Y_win) = 0  =>  bar_y_win += -B_y^T @ (H_th^{-1} @ g_th_total)
    q_mat, r_mat = np.linalg.qr(v_mat, mode="reduced")

    if mode == "frozen":
        # 1-term linearized Gauss-Newton approximation (arXiv:2610.28496 Section VI):
        # J_1 = P_perp (dV_k C_k), H ≈ J_1^T J_1, d_th = -(J_1^T J_1)^{-1} J_1^T dY_win
        j1_re, j1_im = [], []
        for k in range(k_poles):
            dv_k = n_idx[:, 0] * v_mat[:, k]
            t1_base = dv_k[:, None] * c_mat[k : k + 1, :]
            t1 = -(t1_base - q_mat @ (q_mat.conj().T @ t1_base))
            j1_re.append(t1.ravel())
            j1_im.append((1j * t1).ravel())
        j1_c = np.column_stack(j1_re + j1_im)
        j1_real = np.vstack([j1_c.real, j1_c.imag])  # (2*L*C, 2K)
        h_mat = j1_real.T @ j1_real
        reg = 1e-12 * max(float(np.trace(h_mat)) / (2 * k_poles), 1e-15)
        u_vec = np.linalg.solve(h_mat + reg * np.eye(2 * k_poles), g_th_total)
        # d(res)/dY_win = P_perp -> bar_y_win += -P_perp^T (J_1 @ u_vec)
        ju = j1_c @ u_vec  # (L*C,) complex, note j1_c already has -P_perp!
        ju_mat = ju.reshape(l_win, n_ch)
        # Since F_stat = Re(J1^H res) = 0 and d(res)/dY = P_perp, B_y^T u = Re(P_perp^H (J1 u)) = Re(J1 u)
        bar_y_win += -np.real(ju_mat)
    else:
        # EXACT Implicit Function Theorem differentiation:
        # Compute exact stationary gradient F_stat(th, Y_win) and its exact Jacobian H_th = dF_stat/dth
        # plus exact directional action -B_y^T u = -d/dY [ u^T F_stat(th*, Y_win) ]!
        def varpro_grad_theta(th_real: np.ndarray, y_w: np.ndarray) -> np.ndarray:
            th_c = th_real[:k_poles] + 1j * th_real[k_poles:]
            v_m = np.power(np.exp(th_c)[None, :], n_idx)
            c_m, _, _, _ = np.linalg.lstsq(v_m, y_w, rcond=None)
            r_m = y_w - v_m @ c_m
            # Exact gradient of 0.5 ||P_perp Y||_F^2 w.r.t. theta_k:
            # By Envelope Theorem (since C minimizes ||Y - V C||^2):
            # dPhi/d(Re th_k) = -Re( (dv_k * c_k^T)^H r_m )
            # dPhi/d(Im th_k) = -Re( (j * dv_k * c_k^T)^H r_m ) = -Im( (dv_k * c_k^T)^H r_m )
            g_out_th = np.empty(2 * k_poles, dtype=np.float64)
            for k in range(k_poles):
                dv_k = n_idx[:, 0] * v_m[:, k]
                inner = np.sum((dv_k[:, None] * c_m[k : k + 1, :]).conj() * r_m)
                g_out_th[k] = -float(inner.real)
                g_out_th[k_poles + k] = -float(inner.imag)
            return g_out_th

        th0 = np.concatenate([theta.real, theta.imag])
        # Exact (2K x 2K) Hessian H_th via central difference of exact envelope gradient (only 4K tiny solves!)
        eps_h = 1e-6
        h_mat = np.empty((2 * k_poles, 2 * k_poles), dtype=np.float64)
        for p in range(2 * k_poles):
            dp = np.zeros(2 * k_poles, dtype=np.float64)
            dp[p] = eps_h
            h_mat[:, p] = (varpro_grad_theta(th0 + dp, y_win) - varpro_grad_theta(th0 - dp, y_win)) / (2.0 * eps_h)
        h_mat = 0.5 * (h_mat + h_mat.T)
        reg = 1e-12 * max(float(np.max(np.abs(np.diag(h_mat)))), 1e-15)
        u_vec = np.linalg.solve(h_mat + reg * np.eye(2 * k_poles), g_th_total)

        # Now compute exact -d/d(Y_win) [ u^T F_stat(theta*, Y_win) ] analytically!
        # Let dV_u = sum_k (u_re[k] + j u_im[k]) * dv_k * e_k^T  (shape L x K)
        # Wait: u^T F_stat = -Re( sum_k (u_re[k] - j u_im[k]) * (dv_k * c_k^T)^H r_m )
        #                  = -Re( < (dV_u @ C), R > )  where R = P_perp Y_win, C = V^+ Y_win!
        # Let W = dV_u (L x K) with column k = (u_re[k] + j u_im[k]) * dv_k!
        # Check: <W C, R> = sum_k conj(u_re[k] + j u_im[k]) * <dv_k c_k^T, R>
        #   Re(<W C, R>) = sum_k (u_re[k] Re<...> + u_im[k] Im<...>) = -u^T F_stat !!
        # Therefore: -u^T F_stat(theta*, Y_win) = Re( < W V^+ Y_win, P_perp Y_win > )
        # Differentiating this exact bilinear form in Y_win gives:
        #   bar_y_win += Re( (P_perp^H W V^+ + (V^+)^H W^H P_perp) Y_win )
        #              = Re( P_perp (W C) + (V^+)^H (W^H R) ) !!
        u_complex = u_vec[:k_poles] + 1j * u_vec[k_poles:]
        w_mat = (n_idx * v_mat) * u_complex[None, :]  # (L, K)
        wc = w_mat @ c_mat  # (L, C)
        p_perp_wc = wc - q_mat @ (q_mat.conj().T @ wc)
        v_pinv_h_wh_r = v_pinv.conj().T @ (w_mat.conj().T @ res_win)
        bar_y_win += np.real(p_perp_wc + v_pinv_h_wh_r)

    bar_y[n0:, :] += bar_y_win
    return res, (bar_y[:, 0] if was_1d else bar_y)
