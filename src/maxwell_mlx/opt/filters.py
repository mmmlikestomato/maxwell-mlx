"""Differentiable density parameterization, conic filtering, and tanh binarization projection."""

from __future__ import annotations

import mlx.core as mx
import numpy as np


def build_conic_kernel(radius_cells: float) -> mx.array:
    """Build a normalized 2D conic filter kernel of radius ``radius_cells``."""
    r = float(radius_cells)
    if r <= 0.0:
        return mx.ones((1, 1), dtype=mx.float32)
    half = int(np.floor(r))
    coords = np.arange(-half, half + 1, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    dist = np.sqrt(xx * xx + yy * yy)
    w = np.maximum(0.0, 1.0 - dist / (r + 1e-12))
    w /= np.sum(w)
    return mx.array(w, dtype=mx.float32)


def conic_filter_2d(rho: mx.array, kernel: mx.array) -> mx.array:
    """Apply a 2D conic density filter with edge-padding (differentiable via mx.grad)."""
    kh, kw = kernel.shape
    if kh == 1 and kw == 1:
        return rho
    ph = kh // 2
    pw = kw // 2
    # Pad with edge values so boundaries don't artificially bleed toward zero
    # MLX pad supports 'edge' mode
    rho_pad = mx.pad(rho, ((ph, ph), (pw, pw)), mode="edge")
    # MLX conv2d expects NHWC input and OHWI kernel
    inp = rho_pad[None, :, :, None]
    w = kernel[None, :, :, None]
    out = mx.conv2d(inp, w, stride=1, padding=0)
    return out[0, :, :, 0]


def tanh_projection(rho_hat: mx.array, beta: float, eta: float = 0.5) -> mx.array:
    """Smooth Heaviside-like binarization projection pushing densities toward {0, 1}."""
    if beta <= 0.0:
        return rho_hat
    b = mx.array(beta, dtype=mx.float32)
    e = mx.array(eta, dtype=mx.float32)
    num = mx.tanh(b * e) + mx.tanh(b * (rho_hat - e))
    den = mx.tanh(b * e) + mx.tanh(b * (1.0 - e))
    return num / den


def density_to_eps(
    rho: mx.array,
    eps_min: float,
    eps_max: float,
    *,
    kernel: mx.array | None = None,
    beta: float = 0.0,
    eta: float = 0.5,
) -> mx.array:
    """Map latent density ``rho in [0, 1]`` -> filtered -> projected -> physical permittivity."""
    rho_c = mx.clip(rho, 0.0, 1.0)
    rho_f = conic_filter_2d(rho_c, kernel) if kernel is not None else rho_c
    rho_p = tanh_projection(rho_f, beta=beta, eta=eta) if beta > 0.0 else rho_f
    return eps_min + (eps_max - eps_min) * rho_p


def binarization_metric(rho_phys: np.ndarray) -> float:
    """Measure how binary a density field in [0, 1] is: 1.0 = fully binary, 0.0 = all 0.5."""
    r = np.clip(np.asarray(rho_phys, dtype=np.float64), 0.0, 1.0)
    return float(1.0 - 4.0 * np.mean(r * (1.0 - r)))
