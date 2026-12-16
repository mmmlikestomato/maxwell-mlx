"""Differentiable Matrix Pencil late-time extrapolation for high-Q FDTD sensitivities."""

from maxwell_mlx.extrap.matrix_pencil import (
    ExtrapolationResult,
    delayed_convergence_theory,
    extrapolate_dft,
    extrapolate_dft_vjp,
)

__all__ = [
    "ExtrapolationResult",
    "delayed_convergence_theory",
    "extrapolate_dft",
    "extrapolate_dft_vjp",
]
