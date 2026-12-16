"""Differentiable Matrix Pencil late-time extrapolation for high-Q FDTD sensitivities.

Addresses the delayed sensitivity convergence problem analyzed in arXiv:2610.28496
("Delayed Convergence of S-Parameter Sensitivities to Design Parameters in FDTD
Simulations", Oct 2026), grounded in three classical numerical foundations:

1. **Z-transform Region of Convergence (ROC) & dimensionless window decay**:
   Infinite geometric tail summation converges iff ``|z_k| < 1`` (``Re(s_k) < 0``).
   Dominant poles with unresolved decay over the observation window
   (``-Re(s_k) * T_win < min_window_decay``) trigger a consistent direct-only DFT
   fallback in both forward evaluation and VJP instead of artificial unit-circle
   clamping.
2. **Golub-Pereyra Variable-Projection (VarPro) & exact Implicit Function Theorem VJP**:
   Matrix Pencil poles are polished via SVD-stabilized Levenberg-Marquardt to the
   VarPro stationary point ``grad_theta Phi(theta*, Y_win) = 0``, and differentiated
   using the exact closed-form analytic second-order Hessian ``H_th = d^2 Phi / dtheta^2``
   (zero finite-difference step error) and SVD linear solve.
3. **Rayleigh resolution & Hua-Sarkar Cramér-Rao diagnostics**:
   ``ExtrapolationResult`` exposes ``used_extrapolation``, ``fallback_reason``,
   ``retained_rank``, ``min_window_decay_observed``, ``hessian_cond``, and
   ``stationarity_grad_norm`` so callers can detect ill-conditioned or under-resolved
   spectra rather than relying solely on fit residual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ExtrapolationResult:
    """Identified modal poles, completed DFT spectrum, and numerical diagnostics."""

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
    used_extrapolation: bool = True
    fallback_reason: str | None = None
    retained_rank: int = 0
    min_window_decay_observed: float = float("inf")
    hessian_cond: float | None = None
    stationarity_grad_norm: float | None = None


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


def _validate_inputs(
    y_full: np.ndarray,
    dt: float,
    freqs: np.ndarray,
    *,
    window_start_frac: float,
    decimate: int,
    sv_tol: float,
    max_poles: int,
    freq_band: tuple[float, float] | None,
    min_window_decay: float,
) -> tuple[np.ndarray, bool, np.ndarray]:
    """Validate real time-series inputs, sampling interval, frequencies, and options."""
    y_raw = np.asarray(y_full)
    if np.iscomplexobj(y_raw):
        raise TypeError("y_full must be real-valued (complex inputs are not supported).")
    if y_raw.ndim not in (1, 2):
        raise ValueError(f"y_full must be 1D or 2D, got shape {y_raw.shape}.")
    if y_raw.size == 0:
        raise ValueError("y_full must be non-empty.")

    was_1d = y_raw.ndim == 1
    y = y_raw.astype(np.float64, copy=False)
    if was_1d:
        y = y[:, None]
    if not np.all(np.isfinite(y)):
        raise ValueError("y_full must contain only finite real values.")

    if isinstance(dt, (bool, complex)) or not np.isfinite(dt) or float(dt) <= 0.0:
        raise ValueError(f"dt must be a finite positive scalar, got {dt!r}.")

    f_raw = np.asarray(freqs)
    if np.iscomplexobj(f_raw):
        raise TypeError("freqs must be real-valued.")
    f_arr = f_raw.astype(np.float64, copy=False)
    if f_arr.ndim != 1 or f_arr.size == 0:
        raise ValueError(f"freqs must be a non-empty 1D array, got shape {f_arr.shape}.")
    if not np.all(np.isfinite(f_arr)):
        raise ValueError("freqs must contain only finite values.")

    if (
        isinstance(window_start_frac, (bool, complex))
        or not np.isfinite(window_start_frac)
        or not (0.0 <= float(window_start_frac) < 1.0)
    ):
        raise ValueError(f"window_start_frac must lie in [0, 1), got {window_start_frac!r}.")

    if isinstance(decimate, bool) or int(decimate) < 1 or int(decimate) != decimate:
        raise ValueError(f"decimate must be a positive integer, got {decimate!r}.")
    if isinstance(max_poles, bool) or int(max_poles) < 1 or int(max_poles) != max_poles:
        raise ValueError(f"max_poles must be a positive integer, got {max_poles!r}.")
    if not np.isfinite(sv_tol) or float(sv_tol) <= 0.0:
        raise ValueError(f"sv_tol must be finite and positive, got {sv_tol!r}.")
    if not np.isfinite(min_window_decay) or float(min_window_decay) < 0.0:
        raise ValueError(f"min_window_decay must be finite and non-negative, got {min_window_decay!r}.")
    if freq_band is not None:
        if len(freq_band) != 2 or not all(np.isfinite(x) for x in freq_band) or freq_band[0] > freq_band[1]:
            raise ValueError(f"freq_band must be a finite (f_lo, f_hi) tuple with f_lo <= f_hi, got {freq_band!r}.")

    return y, was_1d, f_arr


def _vandermonde(lambdas: np.ndarray, length: int) -> np.ndarray:
    """Build Vandermonde matrix V[n, k] = lambdas[k]**n of shape (length, K)."""
    n = np.arange(length, dtype=np.float64)[:, None]
    return np.power(lambdas[None, :], n)


def _svd_pinv_factors(
    v_mat: np.ndarray, rcond: float = 1e-14
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute SVD-stabilized factors of V without forming V^H V.

    Returns ``(u_k, s_inv, vh_k, v_pinv, vtv_inv)`` where:
        - ``P_perp(X) = X - u_k @ (u_k^H @ X)``
        - ``V^+ = vh_k^H @ diag(s_inv) @ u_k^H``
        - ``(V^H V)^{-1} = vh_k^H @ diag(s_inv^2) @ vh_k``
    """
    u_full, s_full, vh_full = np.linalg.svd(v_mat, full_matrices=False)
    if s_full.size == 0 or s_full[0] <= 0.0:
        k = v_mat.shape[1]
        l_win = v_mat.shape[0]
        return (
            np.zeros((l_win, 0), dtype=np.complex128),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, k), dtype=np.complex128),
            np.zeros((k, l_win), dtype=np.complex128),
            np.zeros((k, k), dtype=np.complex128),
        )
    keep = s_full > rcond * s_full[0]
    u_k = u_full[:, keep]
    s_inv = 1.0 / s_full[keep]
    vh_k = vh_full[keep, :]
    w_k = vh_k.conj().T  # (K, r)
    v_pinv = (w_k * s_inv[None, :]) @ u_k.conj().T
    vtv_inv = (w_k * (s_inv**2)[None, :]) @ vh_k
    return u_k, s_inv, vh_k, v_pinv, vtv_inv


def _matrix_pencil_initial_poles(
    y_win: np.ndarray,
    dt: float,
    *,
    decimate: int = 1,
    sv_tol: float = 1e-5,
    max_poles: int = 16,
    freq_band: tuple[float, float] | None = None,
    min_window_decay: float = 1e-8,
) -> tuple[np.ndarray, str | None]:
    """Multi-channel Hua & Sarkar Matrix Pencil pole extraction in float64.

    Never clamps unit-circle or growing poles to fake decay. Instead inspects
    the dimensionless window decay ``-Re(s_k) * T_win`` and signals
    ``fallback_reason='unresolved_decay'`` when a dominant pole fails the
    Z-transform ROC convergence test.
    """
    l_win = y_win.shape[0]
    y_dec = y_win[::decimate, :]
    l_dec, n_ch = y_dec.shape
    if l_dec < 6:
        return np.array([], dtype=np.complex128), "window_too_short"

    y_win_norm = float(np.linalg.norm(y_win))
    if y_win_norm <= 1e-15:
        return np.array([], dtype=np.complex128), "zero_signal"

    # Normalize each channel by RMS for balanced multi-channel singular values
    rms = np.sqrt(np.mean(np.abs(y_dec) ** 2, axis=0))
    rms = np.where(rms > 1e-15, rms, 1.0)
    y_norm = y_dec / rms[None, :]

    pencil_l = max(2, min(l_dec // 3, l_dec - 2))
    n_rows = l_dec - pencil_l

    blocks = []
    for c in range(n_ch):
        col = y_norm[:, c]
        idx = np.arange(n_rows)[:, None] + np.arange(pencil_l + 1)[None, :]
        blocks.append(col[idx])

    h0 = np.hstack([b[:, :-1] for b in blocks])
    h1 = np.hstack([b[:, 1:] for b in blocks])

    u, sv, vh = np.linalg.svd(h0, full_matrices=False)
    if sv.size == 0 or sv[0] <= 1e-15:
        return np.array([], dtype=np.complex128), "zero_signal"

    order = int(np.sum(sv > sv_tol * sv[0]))
    order = max(1, min(order, max_poles, sv.size))

    u_r = u[:, :order]
    s_inv = 1.0 / sv[:order]
    v_r = vh[:order, :].conj().T  # (n_cols, order)

    # Shifted generalized eigenvalue matrix: Z = Sigma^{-1} U^H H1 V
    z_mat = (s_inv[:, None] * (u_r.conj().T @ h1)) @ v_r
    eigs_dec = np.linalg.eigvals(z_mat)

    dt_dec = dt * decimate
    nyq_dec = 0.5 / dt_dec
    raw_poles: list[complex] = []
    for z in eigs_dec:
        if not np.isfinite(z) or abs(z) < 1e-6 or abs(z) > 1.25:
            continue
        s = np.log(z) / dt_dec
        freq_abs = abs(s.imag) / (2.0 * math.pi)
        if freq_abs > 0.9 * nyq_dec:
            continue
        if freq_band is not None:
            f_lo, f_hi = freq_band
            if not (f_lo <= freq_abs <= f_hi):
                continue
        raw_poles.append(complex(np.exp(s * dt)))

    if not raw_poles:
        return np.array([], dtype=np.complex128), "no_valid_poles"

    # Deduplicate near-identical raw poles before checking ROC decay
    dedup: list[complex] = []
    for z in raw_poles:
        if all(abs(z - z_old) > 1e-7 for z_old in dedup):
            dedup.append(z)
    poles_arr = np.array(dedup, dtype=np.complex128)

    # Evaluate dimensionless total decay across the window: eta_k = -Re(log(z_k)) * L_win
    etas = -np.log(np.abs(poles_arr)) * float(l_win)
    unresolved = etas < min_window_decay

    if np.any(unresolved):
        # Check whether any unresolved/non-decaying pole carries non-negligible signal energy.
        # If it is a real signal component (e.g. DC, undamped cosine, growing mode), abort
        # extrapolation cleanly into direct-only fallback; if it is a tiny spurious noise pole,
        # drop only the spurious pole.
        v_raw = _vandermonde(poles_arr, l_win)
        c_raw, _, _, _ = np.linalg.lstsq(v_raw, y_win, rcond=None)
        for k_idx in np.nonzero(unresolved)[0]:
            comp_norm = float(np.linalg.norm(v_raw[:, k_idx : k_idx + 1] @ c_raw[k_idx : k_idx + 1, :]))
            if comp_norm / y_win_norm > 1e-3:
                return np.array([], dtype=np.complex128), "unresolved_decay"
        poles_arr = poles_arr[~unresolved]
        if poles_arr.size == 0:
            return np.array([], dtype=np.complex128), "unresolved_decay"

    return poles_arr, None


def _varpro_stationarity_grad(v_mat: np.ndarray, c_mat: np.ndarray, res: np.ndarray, n_idx: np.ndarray) -> np.ndarray:
    """Exact Envelope-Theorem gradient of Phi(theta) = 0.5 ||P_perp(theta) Y_win||_F^2."""
    k_poles = v_mat.shape[1]
    g_out = np.empty(2 * k_poles, dtype=np.float64)
    for k in range(k_poles):
        dv_k = n_idx[:, 0] * v_mat[:, k]
        inner = np.sum((dv_k[:, None] * c_mat[k : k + 1, :]).conj() * res)
        g_out[k] = -float(inner.real)
        g_out[k_poles + k] = -float(inner.imag)
    return g_out


def _varpro_analytic_hessian_split(
    v_mat: np.ndarray,
    c_mat: np.ndarray,
    res: np.ndarray,
    n_idx: np.ndarray,
    u_k: np.ndarray,
    v_pinv: np.ndarray,
    vtv_inv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact analytic split ``(j1_real, h_curv)`` with ``H_th = J1^T J1 + H_curv``.

    Keeping ``J1`` unsquared avoids squaring ``cond(J1)`` on closely spaced poles,
    while ``H_curv`` holds every exact O(||R||) second-order residual-curvature term
    from differentiating the Envelope-Theorem gradient ``g_{c,k} = -(d_k^H R) c_k^*``.
    """
    _, k_poles = v_mat.shape
    n_vec = n_idx[:, 0]
    n2_vec = n_vec * n_vec

    d_mat = n_vec[:, None] * v_mat  # (L, K)
    d2_mat = n2_vec[:, None] * v_mat  # (L, K)
    dh_r = d_mat.conj().T @ res  # (K, C)
    d2h_r = d2_mat.conj().T @ res  # (K, C)
    vpinv_d = v_pinv @ d_mat  # (K, K)

    j1_re: list[np.ndarray] = []
    j1_im: list[np.ndarray] = []
    h_curv = np.empty((2 * k_poles, 2 * k_poles), dtype=np.float64)

    for m in range(k_poles):
        dm = d_mat[:, m]  # (L,)
        cm = c_mat[m : m + 1, :]  # (1, C)
        dh_rm = dh_r[m : m + 1, :]  # (1, C)

        # Unsquared Gauss-Newton factor J1[:, m] = -P_perp(d_m c_m^T)
        t1_base = dm[:, None] * cm  # (L, C)
        t1 = -(t1_base - u_k @ (u_k.conj().T @ t1_base))  # (L, C)
        j1_re.append(t1.ravel())
        j1_im.append((1j * t1).ravel())

        # O(||R||) terms of dR and dC:
        vpinv_h_em = v_pinv[m, :].conj()  # (L,) = (V^+)^H e_m
        t2_r = vpinv_h_em[:, None] * dh_rm  # (L, C)
        dh_dr_anti = -(d_mat.conj().T @ t2_r)  # (K, C)

        dc_hol = -(vpinv_d[:, m : m + 1]) @ cm  # (K, C)
        dc_anti = vtv_inv[:, m : m + 1] @ dh_rm  # (K, C)
        term1_m = -np.sum(d2h_r[m, :] * c_mat[m, :].conj())

        for is_imag, alpha in ((False, 1.0), (True, 1j)):
            conj_alpha = np.conj(alpha)
            dc_tot = alpha * dc_hol + conj_alpha * dc_anti  # (K, C)
            dg_curv = -np.sum((conj_alpha * dh_dr_anti) * c_mat.conj(), axis=1) - np.sum(
                dh_r * dc_tot.conj(), axis=1
            )
            dg_curv[m] += conj_alpha * term1_m

            col_idx = (k_poles + m) if is_imag else m
            h_curv[:k_poles, col_idx] = dg_curv.real
            h_curv[k_poles:, col_idx] = dg_curv.imag

    j1_c = np.column_stack(j1_re + j1_im)
    j1_real = np.vstack([j1_c.real, j1_c.imag])  # (2*L*C, 2K)
    return j1_real, 0.5 * (h_curv + h_curv.T)


def _varpro_polish_poles(
    y_win: np.ndarray,
    lambdas_init: np.ndarray,
    *,
    max_iter: int = 60,
    tol: float = 1e-15,
    min_window_decay: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, float, float, str | None]:
    """SVD-stabilized Golub-Pereyra VarPro Levenberg-Marquardt polish of discrete poles.

    Minimizes ``0.5 * ||Y - V(lambda) C||_F^2`` over strictly decaying poles
    (``-Re(theta_k) * L_win >= min_window_decay``) until the IFT stationarity condition
    ``grad_theta Phi = 0`` is tightly satisfied.
    """
    l_win, n_ch = y_win.shape
    k_poles = lambdas_init.size
    if k_poles == 0:
        return lambdas_init, np.zeros((0, n_ch), dtype=np.complex128), 1.0, 0.0, None

    theta = np.log(lambdas_init)  # complex shape (K,)
    n_idx = np.arange(l_win, dtype=np.float64)[:, None]
    y_norm = float(np.linalg.norm(y_win))
    if y_norm <= 1e-15:
        return lambdas_init, np.zeros((k_poles, n_ch), dtype=np.complex128), 0.0, 0.0, "zero_signal"

    max_re_theta = -(min_window_decay / float(l_win)) if min_window_decay > 0.0 else -1e-15

    def eval_res(th: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lam = np.exp(th)
        v_mat = np.power(lam[None, :], n_idx)
        c_mat, _, _, _ = np.linalg.lstsq(v_mat, y_win, rcond=None)
        res = y_win - v_mat @ c_mat
        return v_mat, c_mat, res

    v_mat, c_mat, res = eval_res(theta)
    cost = 0.5 * float(np.sum(np.abs(res) ** 2))
    damping = 1e-7
    y_norm_sq = max(y_norm * y_norm, 1e-30)

    for _ in range(max_iter):
        u_k, _, _, v_pinv, _ = _svd_pinv_factors(v_mat)
        j_cols_re = []
        j_cols_im = []
        for k in range(k_poles):
            dv_k = n_idx[:, 0] * v_mat[:, k]
            t1_base = dv_k[:, None] * c_mat[k : k + 1, :]
            t1 = -(t1_base - u_k @ (u_k.conj().T @ t1_base))
            v_pinv_h_ek = v_pinv[k, :].conj()
            t2 = -v_pinv_h_ek[:, None] * (dv_k.conj() @ res)[None, :]
            j_cols_re.append((t1 + t2).ravel())
            j_cols_im.append((1j * t1 - 1j * t2).ravel())

        j_c = np.column_stack(j_cols_re + j_cols_im)  # (L*C, 2K)
        j_real = np.vstack([j_c.real, j_c.imag])  # (2*L*C, 2K)
        r_real = np.concatenate([res.real.ravel(), res.imag.ravel()])

        jtj = j_real.T @ j_real
        jtr = j_real.T @ r_real
        grad_norm = float(np.max(np.abs(jtr))) / y_norm_sq
        if grad_norm < 1e-14 and cost / y_norm_sq < 1e-28:
            break

        diag_scale = np.maximum(np.diag(jtj), 1e-14)
        try:
            step = -np.linalg.solve(jtj + damping * np.diag(diag_scale), jtr)
        except np.linalg.LinAlgError:
            step, _, _, _ = np.linalg.lstsq(jtj + damping * np.diag(diag_scale), -jtr, rcond=1e-14)

        d_theta = step[:k_poles] + 1j * step[k_poles:]
        theta_new = theta + d_theta

        # Do NOT artificially clamp non-decaying trial steps onto the unit circle;
        # reject via LM trust-region backtracking if a step leaves the strictly decaying ROC.
        if np.any(theta_new.real > max_re_theta) or not np.all(np.isfinite(theta_new)):
            damping = min(damping * 10.0, 1e8)
            if damping >= 1e8:
                break
            continue

        v_new, c_new, res_new = eval_res(theta_new)
        cost_new = 0.5 * float(np.sum(np.abs(res_new) ** 2))

        if cost_new < cost:
            rel_imp = (cost - cost_new) / max(cost, 1e-30)
            theta, v_mat, c_mat, res, cost = theta_new, v_new, c_new, res_new, cost_new
            damping = max(damping * 0.25, 1e-15)
            new_grad = _varpro_stationarity_grad(v_mat, c_mat, res, n_idx)
            new_grad_norm = float(np.max(np.abs(new_grad))) / y_norm_sq
            if new_grad_norm < 1e-14 and (rel_imp < tol or np.linalg.norm(d_theta) < 1e-13):
                break
        else:
            damping = min(damping * 10.0, 1e8)
            if damping >= 1e8:
                break

    final_grad = _varpro_stationarity_grad(v_mat, c_mat, res, n_idx)
    stationarity_norm = float(np.max(np.abs(final_grad))) / y_norm_sq
    lambdas_opt = np.exp(theta)
    rel_fit = float(np.linalg.norm(res)) / y_norm

    # Final ROC check after polish
    if np.any(-theta.real * float(l_win) < min_window_decay):
        return np.array([], dtype=np.complex128), np.zeros((0, n_ch), dtype=np.complex128), 1.0, stationarity_norm, "unresolved_decay"
    return lambdas_opt, c_mat, rel_fit, stationarity_norm, None


def _completed_dft_from_poles(
    y_full: np.ndarray,
    dt: float,
    freqs: np.ndarray,
    n0: int,
    lambdas: np.ndarray,
    residues: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (dft_direct, dft_tail) of shape (n_freqs, C)."""
    n_total, _ = y_full.shape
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
    min_window_decay: float = 1e-8,
) -> ExtrapolationResult:
    """Identify damped poles from late-time FDTD signals and extrapolate DFT to T -> inf.

    Falls back cleanly to ``dft_completed == dft_direct`` (with ``used_extrapolation=False``
    and ``fallback_reason`` populated) if the signal is zero, the window is too short, or
    any dominant pole fails the Z-transform ROC decay threshold ``min_window_decay``.
    """
    y, _, freqs_arr = _validate_inputs(
        y_full,
        dt,
        freqs,
        window_start_frac=window_start_frac,
        decimate=decimate,
        sv_tol=sv_tol,
        max_poles=max_poles,
        freq_band=freq_band,
        min_window_decay=min_window_decay,
    )
    n_total, n_ch = y.shape
    n0 = max(1, int(round(window_start_frac * n_total))) if window_start_frac > 0.0 else 0
    if n0 >= n_total:
        n0 = max(0, n_total - 1)
    y_win = y[n0:, :]
    l_win = y_win.shape[0]

    lam_init, fallback_reason = _matrix_pencil_initial_poles(
        y_win,
        dt,
        decimate=decimate,
        sv_tol=sv_tol,
        max_poles=max_poles,
        freq_band=freq_band,
        min_window_decay=min_window_decay,
    )

    stationarity_norm: float | None = None
    if fallback_reason is None and lam_init.size > 0:
        if polish:
            lambdas, residues, fit_err, stationarity_norm, polish_fb = _varpro_polish_poles(
                y_win, lam_init, min_window_decay=min_window_decay
            )
            if polish_fb is not None:
                fallback_reason = polish_fb
        else:
            v_mat = _vandermonde(lam_init, l_win)
            residues, _, _, _ = np.linalg.lstsq(v_mat, y_win, rcond=None)
            fit_err = float(np.linalg.norm(y_win - v_mat @ residues) / max(np.linalg.norm(y_win), 1e-15))
            lambdas = lam_init
            n_idx = np.arange(l_win, dtype=np.float64)[:, None]
            g_stat = _varpro_stationarity_grad(v_mat, residues, y_win - v_mat @ residues, n_idx)
            stationarity_norm = float(np.max(np.abs(g_stat))) / max(float(np.sum(y_win**2)), 1e-30)
    else:
        lambdas = np.array([], dtype=np.complex128)
        residues = np.zeros((0, n_ch), dtype=np.complex128)
        fit_err = 0.0 if fallback_reason == "zero_signal" else 1.0

    used_extrap = fallback_reason is None and lambdas.size > 0
    if not used_extrap:
        lambdas = np.array([], dtype=np.complex128)
        residues = np.zeros((0, n_ch), dtype=np.complex128)

    dft_direct, dft_tail = _completed_dft_from_poles(y, dt, freqs_arr, n0, lambdas, residues)
    poles_s = np.log(lambdas) / dt if used_extrap else np.array([], dtype=np.complex128)
    alphas = -poles_s.real if used_extrap else np.array([], dtype=np.float64)
    omegas = np.abs(poles_s.imag) if used_extrap else np.array([], dtype=np.float64)
    modal_freqs = omegas / (2.0 * math.pi)
    q_factors = omegas / (2.0 * np.maximum(alphas, 1e-30)) if used_extrap else np.array([], dtype=np.float64)
    decay_taus = 1.0 / np.maximum(alphas, 1e-30) if used_extrap else np.array([], dtype=np.float64)
    min_decay_obs = float(np.min(alphas * (l_win * dt))) if used_extrap else float("inf")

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
        used_extrapolation=used_extrap,
        fallback_reason=fallback_reason,
        retained_rank=int(lambdas.size),
        min_window_decay_observed=min_decay_obs,
        hessian_cond=None,
        stationarity_grad_norm=stationarity_norm,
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
    polish: bool | None = None,
    min_window_decay: float = 1e-8,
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
        - ``"implicit"`` (default): exact Implicit Function Theorem differentiation
          through the VarPro stationary condition using the exact analytic Hessian.
        - ``"frozen"`` (baseline from arXiv:2610.28496): 1-term Gauss-Newton pole
          sensitivity approximation (drops residual curvature term).
    polish : bool, optional
        Whether to run VarPro pole polishing before differentiation. Defaults to
        ``True`` for ``mode="implicit"`` and ``False`` for ``mode="frozen"``; pass
        ``polish=True`` explicitly to compare ``implicit`` vs ``frozen`` on the exact
        same polished fit.
    min_window_decay : float
        Minimum dimensionless total decay ``-Re(s_k) * T_win`` required to extrapolate
        an infinite geometric tail (default ``1e-8``). Signals failing this ROC check
        fall back consistently to direct DFT in both forward and VJP.
    """
    if mode not in ("implicit", "frozen"):
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'implicit' or 'frozen'.")

    y, was_1d, freqs_arr = _validate_inputs(
        y_full,
        dt,
        freqs,
        window_start_frac=window_start_frac,
        decimate=decimate,
        sv_tol=sv_tol,
        max_poles=max_poles,
        freq_band=freq_band,
        min_window_decay=min_window_decay,
    )
    n_total, n_ch = y.shape
    n_freqs = freqs_arr.size

    g_raw = np.asarray(dJ_dYinf, dtype=np.complex128)
    if not np.all(np.isfinite(g_raw)):
        raise ValueError("dJ_dYinf must contain only finite values.")
    if g_raw.ndim == 1:
        if n_ch != 1 or g_raw.shape != (n_freqs,):
            raise ValueError(
                f"1D cotangent shape {g_raw.shape} incompatible with (n_freqs={n_freqs}, n_ch={n_ch})."
            )
        g_out = g_raw[:, None]
    elif g_raw.ndim == 2:
        if g_raw.shape != (n_freqs, n_ch):
            raise ValueError(
                f"Cotangent shape {g_raw.shape} does not match expected {(n_freqs, n_ch)}."
            )
        g_out = g_raw
    else:
        raise ValueError(f"dJ_dYinf must be 1D or 2D, got shape {g_raw.shape}.")

    do_polish = (mode == "implicit") if polish is None else bool(polish)
    res = extrapolate_dft(
        y,
        dt,
        freqs_arr,
        window_start_frac=window_start_frac,
        decimate=decimate,
        sv_tol=sv_tol,
        max_poles=max_poles,
        freq_band=freq_band,
        polish=do_polish,
        min_window_decay=min_window_decay,
    )

    # 1. Direct DFT contribution: Y_dir = exp(-j*2*pi*f*t)*dt @ y
    t = np.arange(n_total, dtype=np.float64)[:, None] * dt
    exp_mat = np.exp(-2j * math.pi * freqs_arr[:, None] * t.T) * dt  # (n_freqs, N)
    bar_y = np.real(exp_mat.conj().T @ g_out)  # (N, C)

    if not res.used_extrapolation or res.lambdas.size == 0:
        return res, (bar_y[:, 0] if was_1d else bar_y)

    k_poles = res.lambdas.size
    n0 = res.n0
    y_win = y[n0:, :]
    l_win = y_win.shape[0]
    lam = res.lambdas
    c_mat = res.residues  # (K, C)
    n_idx = np.arange(l_win, dtype=np.float64)[:, None]
    v_mat = np.power(lam[None, :], n_idx)  # (L, K)

    # 2. Derivatives of J w.r.t. tail parameters (c_mat, theta)
    z_f = np.exp(-2j * math.pi * freqs_arr * dt)[:, None]  # (n_freqs, 1)
    lam_row = lam[None, :]  # (1, K)
    m_pow = n_total - n0
    denom = 1.0 - lam_row * z_f
    geom = dt * (lam_row**m_pow) * (z_f**n_total) / denom  # (n_freqs, K)
    dgeom_dtheta = geom * (m_pow + (lam_row * z_f) / denom)  # (n_freqs, K)

    bar_c = geom.conj().T @ g_out  # (K, C)
    bar_theta_c = np.sum((dgeom_dtheta.conj().T @ g_out) * c_mat.conj(), axis=1)  # (K,)
    g_th_direct = np.concatenate([bar_theta_c.real, bar_theta_c.imag])  # (2K,) real

    # 3. SVD-stabilized backprop through C = V(theta)^+ Y_win (never forms V^H V)
    u_k, s_inv_v, _, v_pinv, vtv_inv = _svd_pinv_factors(v_mat)
    bar_y_win = np.real(v_pinv.conj().T @ bar_c)  # (L, C)

    res_win = y_win - v_mat @ c_mat  # (L, C)
    # Floating-point backward-error floor for lstsq(V, Y_win): when ||R||/||Y|| is below
    # O(eps_mach * max(L, cond(V))), R is pure IEEE-754 roundoff; multiplying it by d^2V
    # and dividing by small s_j^2 can fabricate indefinite curvature on exact noiseless fits.
    cond_v = float(s_inv_v[-1] / s_inv_v[0]) if s_inv_v.size > 0 else 1.0
    res_rel = float(np.linalg.norm(res_win)) / max(float(np.linalg.norm(y_win)), 1e-30)
    res_noise_floor = 100.0 * np.finfo(np.float64).eps * max(float(l_win), cond_v)
    res_eff = np.zeros_like(res_win) if res_rel <= res_noise_floor else res_win

    g_th_via_c = np.zeros(2 * k_poles, dtype=np.float64)
    for k in range(k_poles):
        dv_k = n_idx[:, 0] * v_mat[:, k]
        dc_a = -(v_pinv @ dv_k)[:, None] * c_mat[k : k + 1, :]
        dc_b = vtv_inv[:, k : k + 1] * (dv_k.conj() @ res_eff)[None, :]
        g_th_via_c[k] = float(np.real(np.sum(bar_c.conj() * (dc_a + dc_b))))
        g_th_via_c[k_poles + k] = float(np.real(np.sum(bar_c.conj() * (1j * dc_a - 1j * dc_b))))

    g_th_total = g_th_direct + g_th_via_c  # (2K,) real

    # 4. Backprop g_th_total through theta*(Y_win)
    if mode == "frozen":
        j1_re, j1_im = [], []
        for k in range(k_poles):
            dv_k = n_idx[:, 0] * v_mat[:, k]
            t1_base = dv_k[:, None] * c_mat[k : k + 1, :]
            t1 = -(t1_base - u_k @ (u_k.conj().T @ t1_base))
            j1_re.append(t1.ravel())
            j1_im.append((1j * t1).ravel())
        j1_c = np.column_stack(j1_re + j1_im)
        j1_real = np.vstack([j1_c.real, j1_c.imag])
        h_mat = j1_real.T @ j1_real
        u_h, s_h, vt_h = np.linalg.svd(h_mat)
        res.hessian_cond = float(s_h[0] / max(s_h[-1], 1e-300)) if s_h.size else float("inf")
        keep = s_h > 1e-14 * max(s_h[0], 1e-300)
        u_vec = vt_h[keep, :].T @ ((u_h[:, keep].T @ g_th_total) / s_h[keep])
        ju_mat = (j1_c @ u_vec).reshape(l_win, n_ch)
        bar_y_win += -np.real(ju_mat)
    else:
        # Exact closed-form preconditioned analytic Hessian solve:
        # H_th = J1^T J1 + H_curv = V_J S_J (I + S_J^{-1} V_J^T H_curv V_J S_J^{-1}) S_J V_J^T
        # Factoring J1 directly via SVD avoids squaring cond(J1) on closely spaced poles!
        j1_real, h_curv = _varpro_analytic_hessian_split(
            v_mat, c_mat, res_eff, n_idx, u_k, v_pinv, vtv_inv
        )
        _, s_j, vt_j = np.linalg.svd(j1_real, full_matrices=False)
        keep_j = s_j > 1e-14 * max(s_j[0], 1e-300)
        s_k = s_j[keep_j]
        v_k = vt_j[keep_j, :].T  # (2K, r)
        inv_s = 1.0 / s_k
        # Transform curvature into J1-whitened coordinates: M = I + S^{-1} V^T H_curv V S^{-1}
        m_inner = np.eye(s_k.size, dtype=np.float64) + (inv_s[:, None] * (v_k.T @ h_curv @ v_k) * inv_s[None, :])
        m_inner = 0.5 * (m_inner + m_inner.T)
        u_m, s_m, vt_m = np.linalg.svd(m_inner)
        # Estimate total Hessian condition number as cond(J1)^2 * cond(M)
        cond_j = float(s_j[0] / max(s_j[-1], 1e-300)) if s_j.size else float("inf")
        cond_m = float(s_m[0] / max(s_m[-1], 1e-300)) if s_m.size else float("inf")
        res.hessian_cond = (cond_j * cond_j) * cond_m

        rhs_w = inv_s * (v_k.T @ g_th_total)
        keep_m = s_m > 1e-14 * max(s_m[0], 1e-300)
        sol_w = vt_m[keep_m, :].T @ ((u_m[:, keep_m].T @ rhs_w) / s_m[keep_m])
        u_vec = v_k @ (inv_s * sol_w)

        # Exact closed-form bilinear adjoint for -d/d(Y_win) [ u^T F_stat(theta*, Y_win) ]
        u_complex = u_vec[:k_poles] + 1j * u_vec[k_poles:]
        w_mat = (n_idx * v_mat) * u_complex[None, :]  # (L, K)
        wc = w_mat @ c_mat  # (L, C)
        p_perp_wc = wc - u_k @ (u_k.conj().T @ wc)
        v_pinv_h_wh_r = v_pinv.conj().T @ (w_mat.conj().T @ res_eff)
        bar_y_win += np.real(p_perp_wc + v_pinv_h_wh_r)

    bar_y[n0:, :] += bar_y_win
    return res, (bar_y[:, 0] if was_1d else bar_y)
