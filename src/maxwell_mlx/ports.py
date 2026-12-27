"""Single-mode TMz FDFD ports in lossless uniform leads, exp(+i omega t)."""

import numpy as np

from .core import solve_tmz_slab_mode


def port(ez, eps, frequency, dx, index, stride=1, mode=0):
    """Return forward/backward amplitudes at index, normalized to discrete axial flux.

    Both planes must lie in the same x-invariant guide, outside PML. Square
    cells, unit permeability, transverse Dirichlet walls and isolated mode.
    The common 1/(2 omega dx) power factor cancels between like grids.
    """
    e = np.asarray(ez)
    eps = np.asarray(eps)
    if (
        e.ndim != 2
        or eps.shape != (e.shape[1],)
        or not np.isfinite(e).all()
        or not np.isrealobj(eps)
        or not np.isfinite(eps).all()
        or np.any(eps <= 0)
    ):
        raise ValueError("invalid field or lead")
    if (
        not all(isinstance(i, int) for i in (mode, index, stride))
        or not 0 <= mode < len(eps)
        or index < 0
        or stride <= 0
        or index + stride >= len(e)
        or not (0 < dx < np.inf and 0 < frequency < np.inf)
    ):
        raise ValueError("invalid plane or mode")
    neff, u = solve_tmz_slab_mode(eps, dx, frequency, mode)
    z = np.pi * frequency * dx * neff
    if not 0 < z < 1:
        raise ValueError("no propagating discrete mode")
    q = 2 * np.arcsin(z)
    if abs(np.sin(q * stride)) < 1e-6:
        raise ValueError("singular plane separation")
    a, b = e[[index, index + stride]] @ u
    forward = (a * np.exp(1j * q * stride) - b) / (2j * np.sin(q * stride))
    return np.sqrt(np.sin(q)) * np.array([forward, a - forward])


def scattering(left, right):
    """S11 and S21 for left incidence at the respective port reference planes."""
    a, b = left
    c, d = right
    if not np.isfinite([a, b, c, d]).all() or not abs(a) > 0 or abs(d) > 1e-3 * abs(a):
        raise ValueError(
            "require nonzero left incidence and negligible right incidence"
        )
    return b / a, c / a
