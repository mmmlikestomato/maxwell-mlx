"""Steady-state TMz energy and edge flux, exp(+iωt), µm and c=µ=1."""

import numpy as np

from .diagnostics import sites
from .photonics import _solve_ports, cross_section, mode


def edge_fields(ez, omega, dx):
    """H from discrete Faraday. Average E at each matching H half-cell."""
    hx = 1j * np.diff(ez, axis=1) / (omega * dx)
    hy = -1j * np.diff(ez, axis=0) / (omega * dx)
    sx = -0.25 * np.real((ez[1:] + ez[:-1]) * hy.conj())
    sy = 0.25 * np.real((ez[:, 1:] + ez[:, :-1]) * hx.conj())
    return hx, hy, sx, sy


def balance(sx, sy, dx, a, b, p):
    """Signed net outflow on a source-free box, fields already divided by Pin."""
    span = slice(p + 1, -p - 1)
    cols = slice(a + 1, b + 1)
    left = float(-dx * sx[a, span].sum())
    right = float(dx * sx[b, span].sum())
    top = float(dx * sy[cols, -p - 1].sum())
    bottom = float(-dx * sy[cols, p].sum())
    return {
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "side": top + bottom,
        "closure": left + right + top + bottom,
    }


def guided_channels(d, eps, ez, i):
    """Resolve confined lead modes; report both directions, including other orders."""
    from ..ports import port

    p = d["pml"] + 1
    field = np.pad(ez[i : i + 2, p:-p], ((0, 0), (p, p)))
    lead = cross_section(eps, d, i)
    channels = []
    for j in range(min(16, len(lead))):
        try:
            mode(eps, d, i, d["wavelength"], j)
        except ValueError:
            break
        f, r = port(field, lead, 1 / d["wavelength"], d["dx"], 0, mode=j)
        channels.append([float(abs(f) ** 2), float(abs(r) ** 2)])
    return channels


def analyze(d, straight=False):
    """Unit selected-mode incidence from A. Only lossless, uniform-lead TMz."""
    wl = d["wavelength"]
    order = d.get("order", 0)
    dx = d["dx"]
    p = d["pml"]
    _, _, a, b = sites(d)
    s, ez, eps = _solve_ports(d, wl, order, straight, True)
    omega = 2 * np.pi / wl
    # port() uses sqrt(sin q) normalization; sum of Sx * dx is 1/(2ω).
    power = 1 / (2 * omega)
    hx, hy, sx, sy = edge_fields(ez, omega, dx)
    sx /= power
    sy /= power
    totals = balance(sx, sy, dx, a, b, p)
    A = guided_channels(d, eps, ez, a)
    B = guided_channels(d, eps, ez, b)
    if min(len(A), len(B)) <= order:
        raise ValueError("Selected mode missing from channel decomposition")
    reflection = float(abs(s[0, 0]) ** 2)
    transmission = float(abs(s[1, 0]) ** 2)
    other_out = sum(r for j, (_, r) in enumerate(A) if j != order) + sum(
        f for j, (f, _) in enumerate(B) if j != order
    )
    other_in = sum(f for j, (f, _) in enumerate(A) if j != order) + sum(
        r for j, (_, r) in enumerate(B) if j != order
    )
    end_residual = (
        totals["left"]
        + totals["right"]
        + 1
        - reflection
        - transmission
        - other_out
        + other_in
    )
    totals.update(
        T=transmission,
        R=reflection,
        other_out=other_out,
        other_in=other_in,
        end_residual=end_residual,
        absorption=0.0,
        modes_A=A,
        modes_B=B,
        order=order,
        wl_um=wl,
        dx_um=dx,
        a=a,
        b=b,
        pml=p,
    )
    # Average adjacent magnetic energies, not complex amplitudes, for plotting.
    U = (
        eps[1:-1, 1:-1] * np.abs(ez[1:-1, 1:-1]) ** 2
        + 0.5
        * (
            np.abs(hx[1:-1, :-1]) ** 2
            + np.abs(hx[1:-1, 1:]) ** 2
            + np.abs(hy[:-1, 1:-1]) ** 2
            + np.abs(hy[1:, 1:-1]) ** 2
        )
    ) / (4 * power)
    center = slice(p, -p)
    domain = slice(p + 1, -p - 1)
    xflux = 0.5 * (sx[:-1, 1:-1] + sx[1:, 1:-1])
    yflux = 0.5 * (sy[1:-1, :-1] + sy[1:-1, 1:])
    x = np.arange(p + 1, d["nx"] - p - 1) * dx
    y = np.arange(p + 1, d["ny"] - p - 1) * dx
    data = {
        "x": x,
        "y": y,
        "Ez": ez[domain, domain],
        "eps": eps[domain, domain],
        "energy": U[center, center],
        "Sx": xflux[center, center],
        "Sy": yflux[center, center],
        "edge_x": dx * np.arange(a + 1, b + 1),
        "top": sy[a + 1 : b + 1, -p - 1],
        "bottom": -sy[a + 1 : b + 1, p],
    }
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Non-finite energy or flux")
    return totals, data


def worker(conn, d):
    try:
        conn.send(analyze(d))
    except Exception as exc:  # noqa: BLE001 - forward errors across process boundary
        conn.send(str(exc))
    finally:
        conn.close()
