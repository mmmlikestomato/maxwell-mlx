"""Phase 1 Visual Showcase: 2D TMz wave scattering & photonic nanojet on a dielectric cylinder."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from maxwell_mlx._examples import time_domain
from maxwell_mlx.core import ContinuousWave, LineSource2D, YeeGrid2D
from maxwell_mlx.viz import plot_field_2d, save_wave_gif

ROOT = Path(__file__).resolve().parents[1]


def propagation(*, vacuum=False):
    """Run the same illumination with or without the cylinder."""
    nx, ny = 240, 200
    dx = 0.04  # 25 cells per vacuum wavelength at f0 = 1.0
    npml = 16
    grid = YeeGrid2D(nx=nx, ny=ny, dx=dx, courant=0.95, npml_x=npml, npml_y=npml)

    # Dielectric cylinder (eps_r = 4.0, n = 2.0) generating a photonic nanojet
    x = np.arange(nx) * dx
    y = np.arange(ny) * dx
    xx, yy = np.meshgrid(x, y, indexing="ij")
    cx, cy = 0.50 * grid.lx, 0.50 * grid.ly
    radius = 1.1
    eps_r = np.ones((nx, ny), dtype=np.float64)
    eps_r[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2] = 4.0

    # Smooth Gaussian-windowed plane-wave launcher along x = npml + 14
    src_x = npml + 14
    y_slice = slice(npml + 6, ny - npml - 6)
    y_vals = y[y_slice] - 0.5 * grid.ly
    beam_profile = np.exp(-0.5 * (y_vals / 1.8) ** 2)
    source = LineSource2D(
        x_slice=src_x,
        y_slice=y_slice,
        waveform=ContinuousWave(f0=1.0, ramp_cycles=2.5, amplitude=1.0),
        profile=beam_profile,
    )

    if vacuum:
        eps_r.fill(1.0)
    return time_domain(grid, eps_r, [source]).run(n_steps=420, snapshot_every=10)


def main() -> None:
    res = propagation()
    eps_r = res.materials["eps_r"]
    dx = res.config["grid"]["dx"]
    npml = res.config["boundary"]["npml_x"]
    gif_path = save_wave_gif(
        res.snapshots,
        ROOT / "docs" / "assets" / "phase1_wave_scattering.gif",
        eps_r=eps_r,
        dx=dx,
        npml_x=npml,
        npml_y=npml,
        title_prefix="maxwell-mlx 2D TMz Photonic Nanojet",
        snapshot_steps=res.snapshot_steps.tolist(),
        fps=14,
        dpi=100,
    )
    png_path = ROOT / "docs" / "assets" / "phase1_wave_scattering_final.png"
    plot_field_2d(
        res.fields["Ez"],
        eps_r=eps_r,
        dx=dx,
        npml_x=npml,
        npml_y=npml,
        title="2D TMz Photonic Nanojet (maxwell-mlx · Apple M3)",
        save_path=png_path,
        dpi=160,
    )
    print(
        f"Completed {res.config['n_steps']} steps in {res.performance['wall_time_s']:.3f}s "
        f"({res.performance['throughput_mcells_s']:.1f} Mcells/s)"
    )
    print(f"Saved GIF ({gif_path.stat().st_size / 1024:.1f} KB) -> {gif_path}")
    print(f"Saved PNG ({png_path.stat().st_size / 1024:.1f} KB) -> {png_path}")


if __name__ == "__main__":
    main()
