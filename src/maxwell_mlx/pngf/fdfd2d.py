"""2D TMz Finite-Difference Frequency-Domain (FDFD) solver with stretched-coordinate PML.

Uses normalized natural units (c0 = eps0 = mu0 = 1, omega = k0 = 2*pi*f) and
float64/complex128 sparse direct LU factorization (SciPy SuperLU on Apple M3 CPU).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass(frozen=True)
class FDFDGrid2D:
    """2D structured grid for frequency-domain TMz electromagnetic simulation."""

    nx: int
    ny: int
    dx: float
    dy: float | None = None
    npml_x: int = 12
    npml_y: int = 12
    pml_order: float = 3.0
    pml_r0: float = 1e-8  # Target theoretical PML reflection

    def __post_init__(self) -> None:
        if self.nx < 8 or self.ny < 8:
            raise ValueError(f"FDFD grid too small: ({self.nx}, {self.ny}).")
        if self.dy is None:
            object.__setattr__(self, "dy", self.dx)

    @property
    def n_cells(self) -> int:
        return self.nx * self.ny

    @property
    def lx(self) -> float:
        return (self.nx - 1) * self.dx

    @property
    def ly(self) -> float:
        assert self.dy is not None
        return (self.ny - 1) * self.dy


def _stretched_s_1d(
    n: int,
    d_cell: float,
    npml: int,
    omega: float,
    order: float,
    r0: float,
    half_shift: float = 0.0,
) -> np.ndarray:
    """Compute complex stretched-coordinate PML factor s(u) = 1 + sigma(u)/(j*omega).

    Uses the standard e^{+j*omega*t} convention (s = 1 - j*sigma/omega) so outgoing
    waves decay exponentially inside the PML.
    """
    coords = np.arange(n, dtype=np.float64) + half_shift
    if npml <= 0:
        return np.ones(n, dtype=np.complex128)

    depth = np.zeros(n, dtype=np.float64)
    left = coords < npml
    right_start = (n - 1) - npml
    right = coords > right_start
    depth[left] = (npml - coords[left]) / float(npml)
    depth[right] = (coords[right] - right_start) / float(npml)
    depth = np.clip(depth, 0.0, 1.0)

    pml_len = npml * d_cell
    sigma_max = -((order + 1.0) * math.log(r0)) / (2.0 * pml_len)
    sigma = sigma_max * (depth**order)
    # e^{+j*omega*t} convention -> s = 1 - j * sigma / omega
    return 1.0 - 1j * (sigma / omega)


def build_tmz_curl_operator(grid: FDFDGrid2D, freq: float) -> sp.csc_matrix:
    """Assemble the discrete 2D TMz curl-curl operator D_curl with stretched-coordinate PML.

    Satisfies:
        (D_curl - k0^2 * diag(eps_r)) * Ez = b
    with Dirichlet (PEC) boundary outside the PML rim.
    """
    assert grid.dy is not None
    omega = 2.0 * math.pi * freq
    nx, ny = grid.nx, grid.ny
    dx, dy = grid.dx, grid.dy

    sx_e = _stretched_s_1d(nx, dx, grid.npml_x, omega, grid.pml_order, grid.pml_r0, half_shift=0.0)
    sx_h = _stretched_s_1d(nx, dx, grid.npml_x, omega, grid.pml_order, grid.pml_r0, half_shift=0.5)
    sy_e = _stretched_s_1d(ny, dy, grid.npml_y, omega, grid.pml_order, grid.pml_r0, half_shift=0.0)
    sy_h = _stretched_s_1d(ny, dy, grid.npml_y, omega, grid.pml_order, grid.pml_r0, half_shift=0.5)

    # 1D forward difference D_f (i+1/2) and backward difference D_b (i) with zero boundary outside [0, n-1]
    # Note: -D_b * D_f is the positive-semidefinite discrete -d^2/dx^2 operator
    inv_sx_e = sp.diags(1.0 / sx_e, format="csc")
    inv_sx_h = sp.diags(1.0 / sx_h, format="csc")
    df_x = sp.diags([-1.0, 1.0], [0, 1], shape=(nx, nx), format="csc") / dx
    db_x = sp.diags([-1.0, 1.0], [-1, 0], shape=(nx, nx), format="csc") / dx
    op_x = -(inv_sx_e @ db_x @ inv_sx_h @ df_x)

    inv_sy_e = sp.diags(1.0 / sy_e, format="csc")
    inv_sy_h = sp.diags(1.0 / sy_h, format="csc")
    df_y = sp.diags([-1.0, 1.0], [0, 1], shape=(ny, ny), format="csc") / dy
    db_y = sp.diags([-1.0, 1.0], [-1, 0], shape=(ny, ny), format="csc") / dy
    op_y = -(inv_sy_e @ db_y @ inv_sy_h @ df_y)

    # 2D Kronecker sum with C-order flattening: idx(i, j) = i * ny + j
    ix = sp.eye(nx, format="csc")
    iy = sp.eye(ny, format="csc")
    d_curl = sp.kron(op_x, iy, format="csc") + sp.kron(ix, op_y, format="csc")
    return d_curl.tocsc()


def build_tmz_system_matrix(
    grid: FDFDGrid2D,
    freq: float,
    eps_r: np.ndarray,
    d_curl: sp.csc_matrix | None = None,
) -> sp.csc_matrix:
    """Build full sparse 2D TMz FDFD matrix A = D_curl - k0^2 * diag(eps_r)."""
    eps = np.asarray(eps_r, dtype=np.complex128)
    if eps.shape != (grid.nx, grid.ny):
        raise ValueError(f"Expected eps_r shape {(grid.nx, grid.ny)}, got {eps.shape}.")
    k0 = 2.0 * math.pi * freq
    dc = build_tmz_curl_operator(grid, freq) if d_curl is None else d_curl
    return (dc - sp.diags((k0**2) * eps.ravel(), format="csc")).tocsc()


def solve_tmz_fdfd(
    grid: FDFDGrid2D,
    freq: float,
    eps_r: np.ndarray,
    rhs: np.ndarray,
    d_curl: sp.csc_matrix | None = None,
) -> np.ndarray:
    """Directly solve A(eps_r) * Ez = rhs and return Ez of shape (nx, ny) or (nx, ny, n_rhs)."""
    a_mat = build_tmz_system_matrix(grid, freq, eps_r, d_curl=d_curl)
    lu = spla.splu(a_mat)
    b = np.asarray(rhs, dtype=np.complex128)
    if b.ndim == 2 and b.shape == (grid.nx, grid.ny):
        sol = lu.solve(b.ravel())
        return sol.reshape(grid.nx, grid.ny)
    if b.ndim == 1 and b.size == grid.n_cells:
        return lu.solve(b).reshape(grid.nx, grid.ny)
    sol = lu.solve(b)
    return sol.reshape(grid.nx, grid.ny, -1)
