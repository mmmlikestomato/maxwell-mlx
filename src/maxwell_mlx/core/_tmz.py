"""Shared Yee equations for MLX and NumPy. Only padding needs a backend operation."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

Array = TypeVar("Array")


def step_tmz_cpml(
    ez: Array,
    hx: Array,
    hy: Array,
    psi_hx_y: Array,
    psi_hy_x: Array,
    psi_ez_x: Array,
    psi_ez_y: Array,
    ca_ez: Array,
    cb_ez: Array,
    ch_x: Array,
    ch_y: Array,
    b_ex: Array,
    a_ex: Array,
    inv_k_ex: Array,
    b_ey: Array,
    a_ey: Array,
    inv_k_ey: Array,
    b_hx: Array,
    a_hx: Array,
    inv_k_hx: Array,
    b_hy: Array,
    a_hy: Array,
    inv_k_hy: Array,
    inv_dx: float,
    inv_dy: float,
    *,
    pad: Callable,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """One 2D TMz Yee step with stretched-coordinate CPML."""
    dez_dy = (ez[:, 1:] - ez[:, :-1]) * inv_dy
    psi_hx_y = b_hy * psi_hx_y + a_hy * dez_dy
    hx = hx - ch_y * (dez_dy * inv_k_hy + psi_hx_y)

    dez_dx = (ez[1:, :] - ez[:-1, :]) * inv_dx
    psi_hy_x = b_hx * psi_hy_x + a_hx * dez_dx
    hy = hy + ch_x * (dez_dx * inv_k_hx + psi_hy_x)

    dhy_dx = (hy[1:, 1:-1] - hy[:-1, 1:-1]) * inv_dx
    psi_ez_x = b_ex * psi_ez_x + a_ex * dhy_dx

    dhx_dy = (hx[1:-1, 1:] - hx[1:-1, :-1]) * inv_dy
    psi_ez_y = b_ey * psi_ez_y + a_ey * dhx_dy

    curl_h = (dhy_dx * inv_k_ex + psi_ez_x) - (dhx_dy * inv_k_ey + psi_ez_y)
    ez_int = ca_ez * ez[1:-1, 1:-1] + cb_ez * curl_h
    ez = pad(ez_int, ((1, 1), (1, 1)))
    return ez, hx, hy, psi_hx_y, psi_hy_x, psi_ez_x, psi_ez_y
