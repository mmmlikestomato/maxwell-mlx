"""Minimax discrete-layer design for the PEC fundamental."""

import numpy as np
from scipy.optimize import differential_evolution

DX = 0.005


def cases():
    return np.array(
        np.meshgrid(
            [0.8, 0.9, 1.1, 1.2], [0.9, 0.925, 1.075, 1.1], [0.1, 0.175], [-1, 0, 1]
        )
    ).reshape(4, -1)


def powers(x, conditions, *, compensation=None, cap=None):
    """Optional cap=(epsilon_inf, cells) fixes the port-facing part of each outer layer."""
    if cap is not None and (len(x) != 5 or compensation != "outer"):
        raise ValueError("Caps require outer compensation")
    if compensation is not None and (
        len(x) != 5 or compensation not in ("center", "outer")
    ):
        raise ValueError("Expected center or outer compensation for five sections")
    width, f, delta, bias = conditions[:4]
    if len(conditions) not in (4, 6, 8) or (len(conditions) == 8 and cap is None):
        raise ValueError("Interface offsets require caps and six base rows")
    left, right = conditions[4:6] if len(conditions) >= 6 else (0, 0)
    z = (np.pi * f * DX) ** 2
    transverse = np.sin(np.pi * DX / (2 * width)) ** 2
    lead = 2 * np.arcsin(np.sqrt(z - transverse))
    # Back propagate unit outgoing field across each constant section.
    a, b = np.ones_like(f), np.exp(-1j * lead)
    n = round(x[2])
    sections = [(x[1], n - bias), (x[0], n + bias)]
    if len(x) == 4:
        m = round(x[3])
        sections = [(x[0], m - bias), (x[1], 2 * (n - m)), (x[0], m + bias)]
    if len(x) == 5:
        m, g = round(x[3]), round(x[4])
        first, middle, last = m + bias, 2 * (n - m - g), m - bias
        if compensation == "center":
            middle = middle - left - right
        elif compensation == "outer":
            first, last = first - left, last - right
        sections = [
            (x[0], last),
            (None, g + right),
            (x[1], middle),
            (None, g + left),
            (x[0], first),
        ]
        if cap is not None:
            eps_cap, thickness = cap
            dl, dr = conditions[6:] if len(conditions) == 8 else (0, 0)
            if thickness != round(thickness):
                raise ValueError("Cap thickness must be integral")
            sections = [
                (eps_cap, thickness + dr),
                (x[0], last - thickness - dr),
                *sections[1:-1],
                (x[0], first - thickness - dl),
                (eps_cap, thickness + dl),
            ]
        if compensation and any(np.any(count <= 0) for _, count in sections):
            raise ValueError("Compensation removed a layer")
    for eps, count in sections:
        material = 1 if eps is None else eps + delta / (1 + 2j * np.pi * f * 0.1)
        q = 2 * np.arcsin(np.sqrt(z * material - transverse))
        u = np.sin(count * q) / np.sin(q)
        c = np.cos(count * q)
        a, b = (c + np.cos(q) * u) * a - u * b, u * a - (np.cos(q) * u - c) * b
    incident = (a - b * np.exp(-1j * lead)) / (2j * np.sin(lead))
    return abs(b / incident - 1) ** 2, abs(1 / incident) ** 2


def fit(extra=False, air=False):
    conditions = cases()

    def loss(x):
        if extra and x[3] + (x[4] if air else 0) >= x[2]:
            return 1.0
        r, t = powers(x, conditions)
        return max(r.max() - 0.05, 0.85 - t.min())

    result = differential_evolution(
        loss,
        [(1.5, 4)] * 2
        + [(15, 40)]
        + ([(2, 39)] if extra else [])
        + ([(1, 8)] if air else []),
        integrality=[False, False, True]
        + ([True] if extra else [])
        + ([True] if air else []),
        seed=30,
        tol=1e-7,
    )
    return result.x


if __name__ == "__main__":
    for x in [[2.360724, 2.32247, 34], fit(), fit(True), fit(True, True)]:
        r, t = powers(x, cases())
        print(
            x,
            r.max(),
            t.min(),
            ((r <= 0.05) & (t >= 0.85)).sum(),
            cases()[:, t.argmin()],
        )
