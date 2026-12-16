"""1D slab waveguide eigenmode solver for exact 2D TMz mode injection and overlap monitors."""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import eigh_tridiagonal


def solve_tmz_slab_mode(
    eps_1d: np.ndarray,
    dx: float,
    freq: float,
    mode_index: int = 0,
) -> tuple[float, np.ndarray]:
    """Compute the guided TMz eigenmode (n_eff, ez_profile) of a 1D permittivity profile.

    Solves the discrete 1D Helmholtz eigenvalue problem in normalized units (c0 = 1):
        (d^2 / ds^2 + k0^2 * eps_r(s)) E_z = beta^2 E_z
    with Dirichlet boundary conditions at the ends of the cross-section.

    Returns
    -------
    n_eff : float
        Effective refractive index beta / k0 of the requested guided mode.
    profile : np.ndarray
        Unit-L2-normalized real 1D electric field mode profile (positive peak).
    """
    eps = np.asarray(eps_1d, dtype=np.float64)
    n = eps.size
    if n < 5:
        raise ValueError("1D waveguide cross-section needs at least 5 grid points.")

    k0 = 2.0 * math.pi * freq
    inv_dx2 = 1.0 / (dx * dx)

    # Tridiagonal symmetric matrix for -H_op = -(d^2/ds^2 + k0^2 * eps) so smallest eigvals are guided modes
    # Better: solve H_op directly (largest eigenvalues = highest beta^2)
    diag = (k0**2) * eps - 2.0 * inv_dx2
    off = np.full(n - 1, inv_dx2, dtype=np.float64)

    # Request the top (mode_index + 1) largest eigenvalues
    lo = n - 1 - mode_index
    hi = n - 1
    eigvals, eigvecs = eigh_tridiagonal(diag, off, select="i", select_range=(lo, hi))

    beta_sq = float(eigvals[0])
    if beta_sq <= 0.0:
        raise ValueError(f"Mode {mode_index} is cut off (beta^2 = {beta_sq:.4e} <= 0).")

    mode = eigvecs[:, 0].copy()
    # Fix sign so peak amplitude is positive and unit L2-normalized
    if mode[np.argmax(np.abs(mode))] < 0.0:
        mode = -mode
    mode /= np.linalg.norm(mode)
    n_eff = math.sqrt(beta_sq) / k0
    return n_eff, mode
