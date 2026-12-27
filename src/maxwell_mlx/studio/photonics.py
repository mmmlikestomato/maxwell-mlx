"""Lossless TMz, normalized length in µm, exp(+iωt), x-directed ports."""

import math
from copy import deepcopy

import numpy as np

from .diagnostics import sites
from .model import material, validate


def resample(d, dx):
    """Preserve domain and sites to nearest node, including PML thickness."""
    if d["objects"] and dx != d["dx"]:
        raise ValueError("Physical remesh requires parametric layers only")
    if not 0.001 <= dx <= 10:
        raise ValueError("Pitch outside range")
    scale = d["dx"] / dx

    def node(i):
        return round(i * scale)

    result = d | {
        "dx": dx,
        "nx": node(d["nx"] - 1) + 1,
        "ny": node(d["ny"] - 1) + 1,
        "pml": node(d["pml"]),
        "sx": node(d["sx"]),
        "sy": node(d["sy"]),
        "monitors": [node(i) for i in sites(d)],
        "steps": max(1, node(d["steps"])),
    }
    capacity = (128 * 2**20) // (4 * result["nx"] * result["ny"])
    result["stride"] = max(d["stride"], math.ceil(result["steps"] / max(1, capacity)))
    validate(result)
    return result


def auto_grid(d, ppw):
    if not 8 <= ppw <= 60:
        raise ValueError("Use 8–60 nodes per guided wavelength")
    pitch = (
        math.floor(1000 * d["wavelength"] / ppw / math.sqrt(float(material(d).max())))
        / 1000
    )
    return resample(d, pitch)


def variant(d, key, value):
    q = deepcopy(d)
    if not key.isidentifier() or not math.isfinite(value):
        raise ValueError("Invalid parameter")
    lines = q["cad"]["params"].replace(";", "\n").splitlines()
    for i, line in enumerate(lines):
        if line.partition("=")[0].strip() == key:
            lines[i] = f"{key} = {value:.12g}"
            q["cad"]["params"] = "\n".join(lines)
            return q
    raise ValueError("Unknown parameter: " + key)


def sbend(d, angle):
    """Convert GUI35 symmetric 90° pair to a gentler pair at fixed terminals."""
    if not 0 < angle <= 90:
        raise ValueError("S bend sweep must be in (0,90]")
    rows = d["cad"]["rows"]
    if [r["Kind"] for r in rows] != ["Box", "Box", "Arc", "Arc", "Box"]:
        raise ValueError("Use the GUI35 S bend project")
    a = math.radians(angle)
    radius = 1.6 / (1 - math.cos(a))
    lead = 6.4 - radius * math.sin(a)
    q = variant(variant(d, "r", radius), "lead", lead)
    l, r = q["cad"]["rows"][2:4]
    l.update(X="lead", Y="2.4+r", Angle="-90", Points=str(angle))
    r.update(X="12.8-lead", Y="5.6-r", Angle=str(90 + angle), Points=str(-angle))
    q["cad"]["rows"][1]["Y"] = "2.4"
    q["cad"]["rows"][4]["Y"] = "5.6"
    return q


def cross_section(e, d, i):
    # Continue the cladding beyond the field sampling interval. A Dirichlet
    # wall at the CPML entrance biases beta for modes with long tails.
    p = d["pml"] + 1
    return np.pad(np.asarray(e[i, p:-p], dtype=float), p, mode="edge")


def mode(e, d, i, wl, m):
    from ..core import solve_tmz_slab_mode

    profile = cross_section(e, d, i)
    if not 0 <= m < min(16, len(profile)) or not 0.01 <= wl <= 100:
        raise ValueError("Invalid mode or wavelength")
    n, u = solve_tmz_slab_mode(profile, d["dx"], 1 / wl, m)
    if n * n <= max(profile[0], profile[-1]) or np.pi * n * d["dx"] >= wl:
        raise ValueError(f"M{m} not confined or unresolved at {wl:g} µm")
    return n, u


def _solve_ports(
    d, wl, m, straight, return_field, *, reference_um=None, node_limit=300000,
    eps_override=None, pml_order=3, pml_r0=1e-8, pml_cells=None,
):
    from ..pngf import FDFDGrid2D, solve_tmz_fdfd
    from ..ports import port

    validate(d)
    nx, ny, dx = d["nx"], d["ny"], d["dx"]
    if nx * ny > node_limit:
        raise ValueError(f"Direct solver limit: {node_limit} nodes")
    p = d["pml"]
    _, _, a, b = sites(d)
    left, right = d["sx"], nx - 1 - d["sx"]
    if not (p >= 2 and p + 1 < left < a < a + 1 < b < b + 1 < right < nx - 1 - p):
        raise ValueError("Require PML < source < A < B < mirrored source < PML")
    e = material(d) if eps_override is None else np.array(eps_override, copy=True)
    if e.shape != (nx, ny) or not np.isfinite(e).all() or np.any(e <= 0):
        raise ValueError("Invalid permittivity grid")
    if straight:
        e[:] = e[a].copy()
    if not (np.all(e[: a + 2] == e[a]) and np.all(e[b:] == e[b])):
        raise ValueError("Both leads must be uniform through their port pairs and PML")
    if reference_um is not None:
        anchors = np.asarray(reference_um, dtype=float)
        if anchors.shape != (2,) or not (
            left * dx < anchors[0] <= (a + 1) * dx
            and anchors[0] < anchors[1] < right * dx
            and np.all(e[int(np.floor(anchors[1] / dx + 1e-10)) :] == e[b])
        ):
            raise ValueError("Reference planes must lie in the validated straight leads")
    span = slice(p + 1, -p - 1)
    rhs = np.zeros((nx, ny, 2))
    for j, (source, i) in enumerate(((left, a), (right, b))):
        _, profile = mode(e, d, i, wl, m)
        rhs[source, span, j] = profile[span]
    thickness = p if pml_cells is None else pml_cells
    if type(thickness) is not int or not 2 <= thickness <= p:
        raise ValueError("PML must fit outside the fixed sampling span")
    if not (0 < pml_r0 < 1 and np.isfinite(pml_order) and pml_order > 0):
        raise ValueError("Invalid PML profile")
    g = FDFDGrid2D(
        nx, ny, dx, npml_x=thickness, npml_y=thickness,
        pml_order=pml_order, pml_r0=pml_r0,
    )
    fields = solve_tmz_fdfd(g, 1 / wl, e, rhs.reshape(-1, 2))

    def amplitudes(i):
        return np.stack(
            [
                port(
                    np.pad(fields[i : i + 2, span, j], ((0, 0), (p + 1, p + 1))),
                    cross_section(e, d, i),
                    1 / wl,
                    dx,
                    0,
                    mode=m,
                )
                for j in range(2)
            ],
            axis=1,
        )

    f, r = amplitudes(a)
    t, h = amplitudes(b)
    incident = np.array([f, h])
    if not np.isfinite(incident).all() or np.linalg.cond(incident) > 1e6:
        raise ValueError("Ill-conditioned modal excitation")
    scattering = np.linalg.solve(incident.T, np.array([r, t]).T).T
    if reference_um is not None:
        beta = []
        for i in (a, b):
            index, _ = mode(e, d, i, wl, m)
            beta.append(2 * np.arcsin(np.pi * index * dx / wl) / dx)
        offset = anchors - dx * np.array([a, b])
        phase = np.exp(1j * np.asarray(beta) * offset * [1, -1])
        scattering = phase[:, None] * scattering * phase[None, :]
    if return_field:
        # Same incident-wave normalization as S[:,0]. No source in the control volume.
        drive = np.linalg.solve(incident, [1.0, 0.0])
        return scattering, fields @ drive, e
    return scattering


def matrix(
    d, wl, m=0, straight=False, *, reference_um=None, node_limit=300000,
    eps_override=None, pml_order=3, pml_r0=1e-8, pml_cells=None,
):
    """Return modal S at sampled planes or fixed x coordinates in µm."""
    return _solve_ports(
        d, wl, m, straight, False, reference_um=reference_um, node_limit=node_limit,
        eps_override=eps_override, pml_order=pml_order, pml_r0=pml_r0, pml_cells=pml_cells
    )


def scan(d, waves, m=0, key="", values=(), progress=None):
    """Maximize worst selected-mode forward transmission. No clipped power."""
    cases = [("Original", d)]
    for v in values:
        q = sbend(d, v) if key == "S bend °" else variant(d, key, v)
        cases.append((f"{key} {v:g}", q))
    rows = []
    references = {}
    for label, q in cases:
        lead = material(q)[sites(q)[2]].tobytes()
        if lead not in references:
            references[lead] = {
                wl: float(abs(matrix(q, wl, m, straight=True)[1, 0]) ** 2)
                for wl in waves
            }
        refs = references[lead]
        for wl in waves:
            mat = matrix(q, wl, m)
            row = {"case": label, "mode": m, "dx_um": d["dx"], "um": float(wl)}
            for name, z in zip(("S11", "S12", "S21", "S22"), mat.flat):
                row[name + "_re"] = float(z.real)
                row[name + "_im"] = float(z.imag)
            row["R"] = float(abs(mat[0, 0]) ** 2)
            row["T"] = float(abs(mat[1, 0]) ** 2)
            row["IL_dB"] = -10 * math.log10(max(row["T"], 1e-300))
            row["T_straight"] = refs[wl]
            row["excess_dB"] = row["IL_dB"] + 10 * math.log10(refs[wl])
            row["reciprocity"] = float(abs(mat[0, 1] - mat[1, 0]))
            rows.append(row)
            if progress:
                progress(len(rows), len(cases) * len(waves))
    best = max(
        cases, key=lambda case: min(x["T"] for x in rows if x["case"] == case[0])
    )
    return rows, best


def run_scan(pipe, *args):
    try:
        result = scan(*args, progress=lambda i, n: pipe.send(("progress", i, n)))
        pipe.send(("done", result))
    except Exception as exc:  # noqa: BLE001 - Report solver failures to the parent GUI.
        pipe.send(("error", str(exc)))
    finally:
        pipe.close()
