"""Reproduce the fixed-frequency 99-cell gradient check in Devlogs 07 and 08.

Only the spectral VJP comes from maxwell_mlx. The PEC time step, its
stored-state transpose, and the discrete frequency operator are independent.
"""

import json

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from maxwell_mlx.extrap import extrapolate_dft_vjp

DX = 0.05
DT = 0.95 * DX / np.sqrt(2)
EPS = 2.2
F0 = np.hypot(1 / 1.4, 1 / 1.2) / (2 * np.sqrt(EPS))
HALF_LOSS = EPS * np.pi * F0 * DT / 160
D = EPS + HALF_LOSS
EIG = sum((2 * np.sin(np.pi / (2 * n)) / DX) ** 2 for n in (28, 24))
POLES = np.roots([D, DT**2 * EIG - 2 * EPS, EPS - HALF_LOSS])
FREQ = np.angle(POLES[POLES.imag > 0][0]) / (2 * np.pi * DT)
TIME = np.arange(45000) * DT
WIDTH = 1 / (np.pi * 0.30 * F0)
PEAK = 4.5 * WIDTH
SHIFT = TIME + 0.5 * DT - PEAK
DRIVE = -DT / D * np.sin(2 * np.pi * F0 * SHIFT) * np.exp(-0.5 * (SHIFT / WIDTH) ** 2)


def lap(n):
    return sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n)) / DX**2


# Exclude the PEC wall. Physical indices (6,6) and (22,18) shift by one.
L = sparse.kronsum(lap(23), lap(27), format="csr")
SRC, PROBE = 5 * 23 + 5, 21 * 23 + 17
CELLS = np.arange(27 * 23).reshape(27, 23)[8:19, 7:16].ravel()


def infinite_gradient():
    """Differentiate the discrete transform at fixed frequency and conductivity."""
    z = np.exp(-2j * np.pi * FREQ * DT)
    a = ((1 - z) * EPS + (1 + z) * HALF_LOSS) * sparse.eye(L.shape[0])
    lu = splu((a + DT**2 * z / (1 - z) * L).tocsc())
    b = np.zeros(L.shape[0], complex)
    b[SRC] = D * DT * np.dot(DRIVE, np.exp(-2j * np.pi * FREQ * TIME))
    detector = np.zeros_like(b)
    detector[PROBE] = 1
    # Complex response derivative requires transpose, not Hermitian transpose.
    return (-(1 - z) * lu.solve(b) * lu.solve(detector, trans="T"))[CELLS]


def evaluate(n, exact):
    field = np.zeros(L.shape[0])
    curl = np.zeros_like(field)
    y = np.empty(n)
    local = np.empty((n, CELLS.size))
    for k in range(n):
        curl -= DT * (L @ field)
        nxt = ((EPS - HALF_LOSS) * field + DT * curl) / D
        local[k] = (field[CELLS] - nxt[CELLS]) / D
        nxt[SRC] += DRIVE[k]
        y[k] = nxt[PROBE]
        field = nxt

    def vjp(seed):
        fit, grad = extrapolate_dft_vjp(
            y, DT, np.array([FREQ]), np.array([seed]),
            window_start_frac=min(0.72, max(0.42, 2.2 * PEAK / (n * DT))),
            decimate=6, sv_tol=1e-5, max_poles=14, mode="implicit", polish=True,
        )
        assert fit.used_extrapolation, fit.fallback_reason
        return grad

    weights = vjp(1.0 + 0j) + 1j * vjp(1j)
    bar_field = np.zeros(L.shape[0], complex)
    bar_curl = np.zeros_like(bar_field)
    gradient = np.zeros(CELLS.size, complex)
    for k in reversed(range(n)):
        bar_field[PROBE] += weights[k]
        gradient += local[k] * bar_field[CELLS]
        bar_curl += DT / D * bar_field
        bar_field = (EPS - HALF_LOSS) / D * bar_field - DT * (L @ bar_curl)

    error = gradient - exact
    worst = np.argmax(abs(error / exact))
    i, j = np.unravel_index(worst, (11, 9))
    return dict(
        steps=n, relative_l2=float(np.linalg.norm(error) / np.linalg.norm(exact)),
        max_relative=float(abs(error[worst] / exact[worst])),
        worst_cell=[int(i) + 9, int(j) + 8],
        estimate=np.stack([gradient.real, gradient.imag], axis=1).tolist(),
    )


if __name__ == "__main__":
    reference = infinite_gradient()
    rows = [evaluate(n, reference) for n in (2459, 4099)]
    assert reference.size == 99 and max(r["max_relative"] for r in rows) < 1e-5
    print(json.dumps(dict(
        frequency=FREQ, order="C, x=9..19, y=8..16, [real,imag]",
        exact=np.stack([reference.real, reference.imag], axis=1).tolist(), rows=rows,
    ), allow_nan=False))
