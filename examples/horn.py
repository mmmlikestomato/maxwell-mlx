"""Single-feed thin PEC horns, scalar TMz boundary integral in wavelength units."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import hankel2

from maxwell_mlx.core import C0_SI

L = C0_SI / 2.45e9
K = 2 * np.pi
FEED = np.array([-0.45, 0])
TYPES = ("Straight", "Exponential", "Smooth S")
ANGLES = np.linspace(-180, 180, 3601)


def wall(kind, n):
    u = np.linspace(0, 1, 4 * n + 1)
    y = {
        "Straight": 0.375 + 1.125 * u,
        "Exponential": 0.375 * 4**u,
        "Smooth S": 0.375 + 1.125 * (3 * u**2 - 2 * u**3),
    }[kind]
    x = np.r_[np.linspace(-0.75, 0, 3 * n // 4 + 1)[:-1], 4 * u]
    top = np.column_stack([x, np.r_[np.full(3 * n // 4, 0.375), y]])
    back = np.column_stack(
        [np.full(3 * n // 4 + 1, -0.75), np.linspace(-0.375, 0.375, 3 * n // 4 + 1)]
    )
    return np.vstack([top[::-1] * [1, -1], back[1:-1], top])


def solve(kind, n):
    return solve_path(wall(kind, n))


def solve_path(path):
    """Solve a custom ordered open PEC polyline in wavelengths."""
    mid = (path[1:] + path[:-1]) / 2
    size = np.linalg.norm(np.diff(path, axis=0), axis=1)
    # Panel-integrated unknowns. Average the logarithmic self term analytically.
    d = cdist(mid, mid)
    np.fill_diagonal(d, 1)
    matrix = hankel2(0, K * d)
    np.fill_diagonal(
        matrix, 1 - 2j / np.pi * (np.log(K * size / 4) + np.euler_gamma - 1)
    )
    src = hankel2(0, K * np.linalg.norm(mid - FEED, axis=1))
    currents = np.linalg.solve(matrix, -src)
    residual = abs(matrix @ currents + src).max() / abs(src).max()
    return np.vstack([FEED, mid]), np.r_[1, currents], float(residual)


def pattern(points, w):
    t = np.deg2rad(ANGLES)
    power = (
        abs(np.exp(1j * K * (np.column_stack([np.cos(t), np.sin(t)]) @ points.T)) @ w)
        ** 2
    )
    return power / power.max()


def compare(kind):
    p, q = [pattern(*solve(kind, n)[:2]) for n in (24, 48)]
    return abs(p - q).max(), q


def width(p):
    i = np.flatnonzero((ANGLES > 0) & (p < 0.5))[0]
    return 2 * np.interp(0.5, p[[i, i - 1]], ANGLES[[i, i - 1]])


def sample(points, w):
    # Only compute y>=0 by reflection. Tabulate the radial kernel at lambda/1024.
    x, y = np.meshgrid(np.linspace(-1, 2, 401), np.linspace(0, 1.5, 201))
    grid = np.arange(24000) / 1024
    table = hankel2(0, K * np.maximum(grid, 0.006))
    z = np.zeros_like(x, complex)
    for (px, py), weight in zip(points, w):
        d = np.hypot(x / L - px, y / L - py) * 1024
        i = d.astype(int)
        z += weight * (table[i] + (d - i) * (table[i + 1] - table[i]))
    return np.vstack([z[:0:-1], z])


def main(out):
    import matplotlib.pyplot as plt
    from PIL import Image

    out.mkdir(parents=True)
    fig = plt.figure(figsize=(13, 7.9), facecolor="#f5f8fc")
    ink = "#122f46"
    fig.text(
        0.055,
        0.945,
        "2.45 GHz    /    SINGLE FEED     •     2D TMz",
        color="#1769bd",
        weight="bold",
    )
    fig.text(
        0.055,
        0.884,
        "How the horn wall shapes the beam",
        fontsize=22,
        weight="bold",
        color=ink,
    )
    tag = fig.text(
        0.96, 0.894, "", ha="right", color="#1769bd", weight="bold", fontsize=13
    )
    fields = []
    images = []
    curves = [ANGLES]
    for i, kind in enumerate(TYPES):
        x = 0.057 + 0.317 * i
        top = fig.add_axes([x, 0.607, 0.266, 0.203])
        ax = fig.add_axes([x, 0.14, 0.266, 0.438])
        path = wall(kind, 48) * L
        points, w, _ = solve(kind, 48)
        p = pattern(points, w)
        curves.append(p)
        fields.append(sample(points, w))
        top.set_title(kind, loc="left", color=ink, weight="bold")
        top.set_title(
            f"HPBW  {width(p):.2f}°", loc="right", color="#1769bd", fontsize=10
        )
        top.plot(*(path * 1000).T, lw=3, color=ink)
        top.scatter(*(FEED * L * 1000), color="#ed7026", s=42)
        top.set(
            xlim=(-120, 520),
            ylim=(-200, 200),
            xticks=[0, 200, 400],
            yticks=[-150, 0, 150],
        )
        top.grid(color="#dbe4ec")
        images.append(
            ax.imshow(
                fields[-1].real,
                extent=(-1.00375, 2.00375, -1.50375, 1.50375),
                origin="lower",
                vmin=-1,
                vmax=1,
                cmap="RdBu_r",
            )
        )
        ax.plot(*path.T, lw=1.8, color="white")
        ax.plot(*path.T, lw=0.9, color=ink)
        ax.scatter(*(FEED * L), color="#ed7026", s=14)
        ax.set(xticks=[-1, 0, 1, 2], yticks=[-1.5, -0.75, 0, 0.75, 1.5], xlabel="x (m)")
        if i == 0:
            top.set_ylabel("y (mm)")
            ax.set_ylabel("y (m)")
        for panel in (ax, top):
            panel.tick_params(labelsize=8)
    fig.text(
        0.96,
        0.843,
        "Wall coordinates in mm    /    Orange dot = feed",
        ha="right",
        color=ink,
    )
    cb = fig.colorbar(
        images[0],
        cax=fig.add_axes([0.33, 0.054, 0.34, 0.014]),
        orientation="horizontal",
    )
    np.savetxt(
        out / "power.csv",
        np.column_stack(curves),
        delimiter=",",
        header="degrees,straight,exponential,smooth",
        comments="",
    )
    frames = []
    scale = np.max(np.abs(fields))
    for j in range(-1, 16):
        for im, z in zip(images, fields):
            if j < 0:
                im.set_cmap("viridis")
                im.set_clim(-50, 0)
                im.set_data(20 * np.log10(np.maximum(abs(z) / scale, 1e-6)))
            else:
                im.set_cmap("RdBu_r")
                im.set_clim(-1, 1)
                im.set_data((z * np.exp(2j * np.pi * j / 16)).real / (scale * 0.18))
        cb.ax.tick_params(labelsize=8)
        if j < 0:
            tag.set_text("3 m × 3 m   /   |Ez| in dB")
            fig.savefig(out / "horns.png", dpi=150)
            continue
        tag.set_text(f"Ez   /   {j / 16 / 2.45 * 1000:.0f} ps")
        fig.canvas.draw()
        frames.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))
            .convert("RGB")
            .quantize(256)
        )
    frames[0].save(
        out / "wave.gif", save_all=True, append_images=frames[1:], duration=100, loop=0
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
