"""Publication-grade 2D electromagnetic field visualization and GIF export."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def plot_field_2d(
    field: np.ndarray,
    eps_r: np.ndarray | None = None,
    *,
    dx: float = 1.0,
    dy: float | None = None,
    title: str = "",
    cbar_label: str = r"$E_z$ (a.u.)",
    vmax: float | None = None,
    npml_x: int = 0,
    npml_y: int = 0,
    save_path: str | Path | None = None,
    dpi: int = 160,
) -> plt.Figure:
    """Plot a 2D electromagnetic field snapshot with optional dielectric contour & PML box."""
    dy = dx if dy is None else dy
    nx, ny = field.shape
    extent = [0.0, (nx - 1) * dx, 0.0, (ny - 1) * dy]

    peak = float(np.max(np.abs(field))) if vmax is None else float(vmax)
    peak = max(peak, 1e-12)

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=dpi)
    im = ax.imshow(
        field.T,
        origin="lower",
        extent=extent,
        cmap="RdBu_r",
        vmin=-peak,
        vmax=peak,
        interpolation="bilinear",
    )

    if eps_r is not None and eps_r.shape == field.shape and np.ptp(eps_r) > 1e-6:
        mid = 0.5 * (float(np.min(eps_r)) + float(np.max(eps_r)))
        xs = np.linspace(0.0, (nx - 1) * dx, nx)
        ys = np.linspace(0.0, (ny - 1) * dy, ny)
        ax.contour(xs, ys, eps_r.T, levels=[mid], colors="black", linewidths=1.2, alpha=0.85)

    if npml_x > 0 or npml_y > 0:
        x0, x1 = npml_x * dx, (nx - 1 - npml_x) * dx
        y0, y1 = npml_y * dy, (ny - 1 - npml_y) * dy
        rect = plt.Rectangle(
            (x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#333333", linestyle="--", linewidth=0.9
        )
        ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if title:
        ax.set_title(title, fontsize=11, pad=8)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return fig


def save_wave_gif(
    snapshots: list[np.ndarray],
    out_path: str | Path,
    *,
    eps_r: np.ndarray | None = None,
    dx: float = 1.0,
    dy: float | None = None,
    npml_x: int = 0,
    npml_y: int = 0,
    title_prefix: str = "maxwell-mlx 2D FDTD",
    snapshot_steps: list[int] | None = None,
    fps: int = 16,
    vmax_percentile: float = 99.2,
    dpi: int = 110,
) -> Path:
    """Render a compact palette-quantized animated GIF from FDTD field snapshots."""
    if not snapshots:
        raise ValueError("snapshots list is empty.")

    stack = np.stack(snapshots, axis=0)
    vmax = float(np.percentile(np.abs(stack), vmax_percentile))
    vmax = max(vmax, 1e-12)

    frames: list[Image.Image] = []
    for idx, snap in enumerate(snapshots):
        step_label = f"step {snapshot_steps[idx]}" if snapshot_steps else f"frame {idx}"
        fig = plot_field_2d(
            snap,
            eps_r=eps_r,
            dx=dx,
            dy=dy,
            title=f"{title_prefix} ({step_label})",
            vmax=vmax,
            npml_x=npml_x,
            npml_y=npml_y,
            dpi=dpi,
        )
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba).convert("RGB").quantize(colors=128))
        plt.close(fig)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(20, int(round(1000.0 / fps)))
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out
