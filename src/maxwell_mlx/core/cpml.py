"""Stretched-coordinate Convolutional Perfectly Matched Layer (CPML) for 2D Yee grids.

Implements Roden & Gedney (2000) / Taflove Ch. 7 recursive convolution profiles
evaluated at exact staggered integer (E) and half-integer (H) Yee coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from maxwell_mlx.core.grid import YeeGrid2D


@dataclass(frozen=True)
class CPMLParams:
    """Polynomial grading parameters for stretched-coordinate CPML."""

    m: float = 3.0
    m_alpha: float = 1.0
    kappa_max: float = 5.0
    alpha_max: float = 0.05
    sigma_factor: float = 0.8  # sigma_max = sigma_factor * (m + 1) / d_cell


@dataclass(frozen=True)
class CPMLCoeffs2D:
    """1D broadcastable MLX float32 CPML coefficients for 2D TMz and TEz updates.

    Shapes:
        - e_x*: (nx - 2, 1)  aligned with interior integer x-nodes i = 1..nx-2
        - e_y*: (1, ny - 2)  aligned with interior integer y-nodes j = 1..ny-2
        - h_x*: (nx - 1, 1)  aligned with half-integer x-nodes i + 0.5 = 0.5..nx-1.5
        - h_y*: (1, ny - 1)  aligned with half-integer y-nodes j + 0.5 = 0.5..ny-1.5
    """

    b_ex: mx.array
    a_ex: mx.array
    inv_k_ex: mx.array
    b_ey: mx.array
    a_ey: mx.array
    inv_k_ey: mx.array

    b_hx: mx.array
    a_hx: mx.array
    inv_k_hx: mx.array
    b_hy: mx.array
    a_hy: mx.array
    inv_k_hy: mx.array


def _profile_1d(
    coords: np.ndarray,
    n_nodes: int,
    npml: int,
    cell_size: float,
    dt: float,
    params: CPMLParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (b, a, 1/kappa) along one axis at exact coordinate positions."""
    if npml <= 0:
        zeros = np.zeros_like(coords, dtype=np.float64)
        ones = np.ones_like(coords, dtype=np.float64)
        return zeros, zeros, ones

    depth = np.zeros_like(coords, dtype=np.float64)
    left_mask = coords < npml
    right_start = (n_nodes - 1) - npml
    right_mask = coords > right_start

    depth[left_mask] = (npml - coords[left_mask]) / float(npml)
    depth[right_mask] = (coords[right_mask] - right_start) / float(npml)
    depth = np.clip(depth, 0.0, 1.0)

    active = depth > 0.0
    sigma_max = params.sigma_factor * (params.m + 1.0) / cell_size

    sigma = np.zeros_like(depth)
    kappa = np.ones_like(depth)
    alpha = np.zeros_like(depth)

    d_act = depth[active]
    sigma[active] = sigma_max * (d_act**params.m)
    kappa[active] = 1.0 + (params.kappa_max - 1.0) * (d_act**params.m)
    alpha[active] = params.alpha_max * ((1.0 - d_act) ** params.m_alpha)

    b = np.zeros_like(depth)
    a = np.zeros_like(depth)
    b[active] = np.exp(-((sigma[active] / kappa[active]) + alpha[active]) * dt)
    denom = sigma[active] * kappa[active] + (kappa[active] ** 2) * alpha[active]
    a[active] = np.where(denom > 0.0, sigma[active] * (b[active] - 1.0) / denom, 0.0)

    return b, a, 1.0 / kappa


def build_cpml_2d(grid: YeeGrid2D, params: CPMLParams | None = None) -> CPMLCoeffs2D:
    """Build broadcastable MLX float32 CPML coefficient arrays for ``grid``."""
    p = params or CPMLParams()
    assert grid.dy is not None
    dt = grid.dt

    ex_coords = np.arange(1, grid.nx - 1, dtype=np.float64)
    ey_coords = np.arange(1, grid.ny - 1, dtype=np.float64)
    hx_coords = np.arange(0, grid.nx - 1, dtype=np.float64) + 0.5
    hy_coords = np.arange(0, grid.ny - 1, dtype=np.float64) + 0.5

    b_ex, a_ex, inv_k_ex = _profile_1d(ex_coords, grid.nx, grid.npml_x, grid.dx, dt, p)
    b_ey, a_ey, inv_k_ey = _profile_1d(ey_coords, grid.ny, grid.npml_y, grid.dy, dt, p)
    b_hx, a_hx, inv_k_hx = _profile_1d(hx_coords, grid.nx, grid.npml_x, grid.dx, dt, p)
    b_hy, a_hy, inv_k_hy = _profile_1d(hy_coords, grid.ny, grid.npml_y, grid.dy, dt, p)

    return CPMLCoeffs2D(
        b_ex=mx.array(b_ex[:, None], dtype=mx.float32),
        a_ex=mx.array(a_ex[:, None], dtype=mx.float32),
        inv_k_ex=mx.array(inv_k_ex[:, None], dtype=mx.float32),
        b_ey=mx.array(b_ey[None, :], dtype=mx.float32),
        a_ey=mx.array(a_ey[None, :], dtype=mx.float32),
        inv_k_ey=mx.array(inv_k_ey[None, :], dtype=mx.float32),
        b_hx=mx.array(b_hx[:, None], dtype=mx.float32),
        a_hx=mx.array(a_hx[:, None], dtype=mx.float32),
        inv_k_hx=mx.array(inv_k_hx[:, None], dtype=mx.float32),
        b_hy=mx.array(b_hy[None, :], dtype=mx.float32),
        a_hy=mx.array(a_hy[None, :], dtype=mx.float32),
        inv_k_hy=mx.array(inv_k_hy[None, :], dtype=mx.float32),
    )
