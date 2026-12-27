"""Matplotlib views of SimulationResult, using normalized L and T=L/c0."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter

from . import analysis


def _axes(ax):
    return ax if ax is not None else plt.subplots(layout="constrained")[1]


def _map(r, a, title, label, cmap, ax, *, limits=(None, None), outline=True):
    ax = _axes(ax)
    g = r.config["grid"]
    x, y = [np.arange(g["n" + key]) * g["d" + key] for key in "xy"]
    u, v = [s if n == len(s) else (s[:-1] + s[1:]) / 2 for s, n in zip((x, y), a.shape)]
    img = ax.imshow(
        a.T,
        origin="lower",
        extent=(
            u[0] - g["dx"] / 2,
            u[-1] + g["dx"] / 2,
            v[0] - g["dy"] / 2,
            v[-1] + g["dy"] / 2,
        ),
        interpolation="nearest",
        cmap=cmap,
        vmin=limits[0],
        vmax=limits[1],
    )
    if outline:
        for key in ("eps_r", "sigma_e", "mu_r"):
            m = r.materials[key]
            if np.ptp(m):
                ax.contour(
                    x,
                    y,
                    m.T,
                    levels=[(m.min() + m.max()) / 2],
                    colors="#384550",
                    linewidths=0.8,
                )
    ax.set(title=title, xlabel="x [L]", ylabel="y [L]")
    ax.figure.colorbar(img, ax=ax, label=label, shrink=0.8)
    return ax


def structure(r, *, material="eps_r", ax=None):
    """Plot a node material map."""
    label = {
        "eps_r": "Relative permittivity",
        "mu_r": "Relative permeability",
        "sigma_e": "Conductivity [sim.]",
    }[material]
    return _map(
        r,
        r.materials[material],
        "Material distribution",
        label,
        "Greys",
        ax,
        outline=False,
    )


def _primary(r):
    return "Ez" if "Ez" in r.fields else "Hz"


def field(r, component=None, *, view="real", rhs=0, ax=None):
    """Plot real, imag, magnitude or phase of a selected final component."""
    k = component or _primary(r)
    a = r.fields[k]
    if r.time is None:
        stamp = f"f = {r.frequency[0]:.4g} /T"
        if a.ndim == 3:
            a = a[:, :, rhs]
            stamp += f" · RHS {rhs}"
        elif rhs != 0:
            raise ValueError("only one RHS")
    else:
        t = r.time[-1] + r.metadata["field_time_offsets"][k] * r.config["dt"]
        stamp = f"t = {t:.4g} T"
    if view in ("imag", "phase") and not np.iscomplexobj(a):
        raise ValueError("view requires complex fields")
    peak = float(abs(a).max()) or 1.0
    if view in ("real", "imag"):
        data, cmap, limits = getattr(a, view), "RdBu_r", (-peak, peak)
    elif view == "magnitude":
        data, cmap, limits = abs(a), "viridis", (0, peak)
    elif view == "phase":
        data, cmap, limits = np.angle(a), "twilight", (-np.pi, np.pi)
    else:
        raise ValueError("view must be real, imag, magnitude or phase")
    return _map(
        r,
        data,
        f"{k} · {view} · {stamp}",
        "Phase [rad]" if view == "phase" else f"{k} [a.u.]",
        cmap,
        ax,
        limits=limits,
    )


def energy(r, *, previous_e=None, ax=None):
    """Display instantaneous energy density at final magnetic-field time."""
    a = analysis.energy(r, previous_e=previous_e)
    t = (
        r.time[-1]
        + r.config["dt"]
        * r.metadata["field_time_offsets"][_primary(r) if "Hz" in r.fields else "Hx"]
    )
    return _map(
        r,
        a,
        f"Energy density · t = {t:.4g} T",
        "Energy density [a.u.]",
        "inferno",
        ax,
        limits=(0, None),
    )


def probe(r, name, *, ax=None):
    """Plot a point trace at recorded times."""
    m = r.monitors[name]
    if m.kind != "probe":
        raise ValueError("select a point probe")
    ax = _axes(ax)
    ax.plot(r.time, m.values, color="#12668a")
    ax.set(
        title=f"{name} · {m.component} {m.selection}",
        xlabel="Time [T]",
        ylabel=f"{m.component} [a.u.]",
    )
    return ax


def spectrum(r, name, *, window="hann", ax=None):
    """Plot a coherent-gain-corrected one-sided magnitude spectrum."""
    f, a = analysis.spectrum(r, name, window=window)
    ax = _axes(ax)
    ax.plot(f, abs(a), color="#1769bd")
    ax.set(
        title=f"{name} · {window} spectrum",
        xlabel="Frequency [1/T]",
        ylabel="Peak amplitude [a.u.]",
    )
    return ax


def summary(r, *, name=None):
    """Build a structure and field figure with optional probe and spectrum."""
    if name is None and r.time is not None and len(r.time) >= 3:
        name = next((k for k, v in r.monitors.items() if v.kind == "probe"), None)
    rows = 1 if name is None else 2
    fig, axs = plt.subplots(
        rows, 2, figsize=(10, 3.9 * rows), layout="constrained", squeeze=False
    )
    structure(r, ax=axs[0, 0])
    field(r, ax=axs[0, 1], view="real" if r.time is not None else "magnitude")
    if name is not None:
        probe(r, name, ax=axs[1, 0])
        spectrum(r, name, ax=axs[1, 1])
    return fig


def animate(r, path, *, fps=12):
    """Write a GIF with one fixed symmetric color scale for all recorded frames."""
    if not r.snapshots or fps <= 0:
        raise ValueError("need snapshots and positive fps")
    peak = max(float(abs(a).max()) for a in r.snapshots) or 1.0
    k = _primary(r)
    ax = _map(r, r.snapshots[0], k, f"{k} [a.u.]", "RdBu_r", None, limits=(-peak, peak))
    writer = PillowWriter(fps=fps)
    try:
        with writer.saving(ax.figure, str(path), dpi=100):
            for step, a in zip(r.snapshot_steps, r.snapshots, strict=True):
                ax.images[0].set_data(a.T)
                ax.set_title(f"{k} · step {step} · t = {r.time[step]:.4g} T")
                writer.grab_frame()
    finally:
        plt.close(ax.figure)
