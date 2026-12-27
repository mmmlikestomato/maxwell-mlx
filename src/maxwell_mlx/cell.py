"""TMz periodic cell with diagonal in-plane permeability. exp(+i omega t)."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def debye(freq, eps_inf, delta, tau):
    """Relative permittivity. tau and 1/freq share normalized time units."""
    if (
        not np.isfinite([freq, eps_inf, delta, tau]).all()
        or min(freq, eps_inf, tau) <= 0
        or delta < 0
    ):
        raise ValueError("invalid passive Debye parameters")
    return eps_inf + delta / (1 + 2j * np.pi * freq * tau)


def lap(n, dx, phase):
    """Negative second difference with u[n]=exp(i phase) u[0]."""
    if n < 3 or not np.isfinite([dx, phase]).all() or dx <= 0 or not np.isreal(phase):
        raise ValueError("invalid cell")
    a = sparse.diags(
        [-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), dtype=complex, format="lil"
    )
    a[0, -1] = -np.exp(-1j * phase)
    a[-1, 0] = -np.exp(1j * phase)
    return a.tocsc() / dx**2


def operator(eps, dx, freq, phase=(0.0, 0.0), mu=(1.0, 1.0)):
    """Doubly periodic scalar Ez operator. mu=(mu_x,mu_y) is spatially constant."""
    eps = np.asarray(eps)
    if (
        eps.ndim != 2
        or not np.isfinite(eps).all()
        or np.any(eps.imag > 0)
        or not np.isfinite([freq, *mu]).all()
        or min(freq, *mu) <= 0
    ):
        raise ValueError("expected passive permittivity and positive frequency and mu")
    nx, ny = eps.shape
    mx, my = mu
    x, y = phase
    return (
        sparse.kron(lap(nx, dx, x), sparse.eye(ny)) / my
        + sparse.kron(sparse.eye(nx), lap(ny, dx, y)) / mx
        - sparse.diags((2 * np.pi * freq) ** 2 * eps.ravel())
    ).tocsc()


def solve(eps, dx, freq, rhs, **kwargs):
    """Forced cell away from eigenfrequencies, with residual check."""
    a = operator(eps, dx, freq, **kwargs)
    b = np.asarray(rhs)
    if b.shape != np.shape(eps) or not np.isfinite(b).all():
        raise ValueError("invalid forcing")
    u = spsolve(a, b.ravel())
    if not np.isfinite(u).all() or np.linalg.norm(
        a @ u - b.ravel()
    ) > 1e-8 * np.linalg.norm(b):
        raise ArithmeticError("cell solve failed")
    return u.reshape(b.shape)


def slab(layers, dx, freq, phase_y=0.0, mu=(1.0, 1.0)):
    """Normal-incidence periodic slab, identical vacuum leads, phase_y must be zero.

    Eliminate the exterior analytically at both interfaces. Reference planes
    are the first and last layer nodes. Uniform mu extends into both leads.
    """
    if phase_y != 0:
        raise ValueError("normal incidence only")
    eps = np.asarray(layers)
    if (
        eps.ndim != 1
        or len(eps) < 3
        or not np.isfinite(eps).all()
        or np.any(eps.imag > 0)
        or min(mu) <= 0
        or not np.isfinite([dx, freq, *mu]).all()
        or min(dx, freq) <= 0
    ):
        raise ValueError("invalid slab")
    z = np.pi * freq * dx * np.sqrt(mu[1])
    if z >= 1:
        raise ValueError("lead cutoff")
    q = 2 * np.arcsin(z)
    diag = 2 - 4 * z * z * eps.astype(complex)
    diag[[0, -1]] -= np.exp(-1j * q)
    rhs = np.zeros(len(eps), complex)
    rhs[0] = 2j * np.sin(q)
    u = spsolve(
        sparse.diags(
            [-1, diag, -1], [-1, 0, 1], shape=(len(eps), len(eps)), format="csc"
        ),
        rhs,
    )
    return u[0] - 1, u[-1]
