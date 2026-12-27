"""Draw four 1920x1080 records using numerical data only."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

O = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tmp/demux22")


def movie(name, title, n, draw, delay):
    frames = []
    for i in range(n):
        fig = plt.figure(figsize=(12, 6.75), dpi=160, facecolor="#f6f9fc")
        fig.text(
            0.055,
            0.94,
            "MAXWELL  /  MLX     •     1 × 4     /     TMz",
            color="#1769bd",
            weight="bold",
        )
        fig.text(0.055, 0.866, title, fontsize=21, weight="bold", color="#132d46")
        fig.text(0.94, 0.88, f"{i + 1:02}  /  {n:02}", ha="right")
        fig.add_artist(
            plt.Rectangle((0.055, 0.034), 0.89 * (i + 1) / n, 0.006, color="#1769bd")
        )
        draw(fig, i)
        fig.canvas.draw()
        frames.append(
            Image.fromarray(
                np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            ).quantize(192)
        )
        plt.close(fig)
    p = O / (name + ".gif")
    frames[0].save(
        p,
        save_all=True,
        append_images=frames[1:],
        duration=[delay] * (n - 1) + [1400],
        loop=0,
        optimize=False,
    )
    with Image.open(p) as im:
        assert im.n_frames == n
        for i in range(n):
            im.seek(i)
            im.load()
    print(name, n, flush=True)


def plot():
    binary = np.load(O / "binary.npy")
    waves = np.stack([np.load(O / f"wave{w}.npy") for w in (1450, 1500, 1550, 1600)])
    peak = abs(waves).max()

    def panel(ax, z, limit, cmap="RdBu_r"):
        img = ax.imshow(
            z.T,
            origin="lower",
            extent=(-5.46, 5.42, -3.86, 3.82),
            cmap=cmap,
            vmin=-limit if cmap == "RdBu_r" else 0,
            vmax=limit,
            aspect="auto",
        )
        ax.contour(
            (np.arange(150) - 75) * 0.04,
            (np.arange(150) - 75) * 0.04,
            binary.T,
            levels=[0.5],
            colors="#263947",
            linewidths=0.25,
            alpha=0.45,
        )
        ax.set(xlabel="x [µm]", ylabel="y [µm]")
        return img

    def pulse(fig, i):
        for k in range(4):
            ax = fig.add_axes(
                [0.078 + 0.43 * (k % 2), 0.535 - 0.365 * (k // 2), 0.36, 0.25]
            )
            im = panel(ax, waves[k, i] / peak, 1)
            ax.set_title(f"{1450 + k * 50} nm carrier")
        fig.colorbar(
            im, cax=fig.add_axes([0.9, 0.17, 0.013, 0.6]), label="Ez / global peak"
        )
        fig.text(
            0.72, 0.879, f"{i * 25 * 0.95 * 0.04 / np.sqrt(2) * 1e9 / 299792458:.2f} fs"
        )

    movie("propagation", "Four pulsed inputs · binary layout", 80, pulse, 85)
    a = np.loadtxt(O / "opt1.csv", delimiter=",")

    def design(fig, i):
        r = np.load(O / f"s1_{i:03}.npz")
        ax = fig.add_axes([0.065, 0.21, 0.34, 0.55])
        ax.imshow(
            r["x"].T,
            cmap="Greys",
            origin="lower",
            extent=(-3, 3, -3, 3),
            vmin=0,
            vmax=1,
        )
        ax.set(
            title="Material density  ·  0 white, 1 black",
            xlabel="x [µm]",
            ylabel="y [µm]",
        )
        ax = fig.add_axes([0.51, 0.495, 0.41, 0.28])
        ax.plot(a[: i + 1, 0], a[: i + 1, 1], color="#1769bd")
        ax.set(xlim=(0, 50), ylim=(0, 1), title="Joint objective", xlabel="Iteration")
        ax = fig.add_axes([0.51, 0.116, 0.41, 0.235])
        ax.imshow(r["t"], vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set(
            xticks=range(4),
            xticklabels=["Port 1", "Port 2", "Port 3", "Port 4"],
            yticks=range(4),
            yticklabels=["1450 nm", "1500 nm", "1550 nm", "1600 nm"],
        )
        for j, k in np.ndindex(4, 4):
            v = r["t"][j, k]
            ax.text(
                k,
                j,
                f"{v:.1%}",
                ha="center",
                va="center",
                color="white" if v < 0.55 else "black",
            )

    movie("optimization", "Adjoint optimization · continuous density", 50, design, 140)
    spec = np.load(O / "nominal.npz")
    z = abs(np.load(O / "sweep.npy"))

    def sweep(fig, i):
        ax = fig.add_axes([0.065, 0.245, 0.39, 0.46])
        im = panel(ax, z[i] / z.max(), 1, "viridis")
        ax.set_title(f"{1400 + 5 * i} nm · raw DFT / global peak")
        fig.colorbar(im, ax=ax, shrink=0.7)
        ax = fig.add_axes([0.55, 0.21, 0.39, 0.52])
        ax.plot(spec["waves"] * 1000, spec["t"], label=["P1", "P2", "P3", "P4"])
        ax.axvline(1400 + 5 * i, color="black", ls="--")
        ax.legend(ncol=2)
        ax.set(
            xlabel="Wavelength [nm]",
            ylabel="Normalized modal transmission",
            xlim=(1400, 1650),
            ylim=(0, 1),
        )

    movie("spectrum", "Broadband response · binary layout", 51, sweep, 100)
    rows = json.loads((O / "cost.json").read_text())[:2]

    def speed(fig, i):
        t = i / 39 * max(r["seconds"] for r in rows)
        ax = fig.add_axes([0.14, 0.27, 0.76, 0.43])
        ax.barh(
            ["MLX CPU", "Metal"],
            [min(1, t / r["seconds"]) for r in rows],
            color=["#1769bd", "#038578"],
            height=0.52,
        )
        for j, r in enumerate(rows):
            ax.text(
                0.025,
                j,
                f"{r['seconds']:.3f} s   /   {r['peak_MiB']:.1f} MiB",
                va="center",
                bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
            )
        ax.set(
            xlim=(0, 1),
            xlabel="Fraction of measured runtime",
            title=f"Small · 512 × 384 · 2000 steps      {t:.3f} s",
        )
        fig.text(
            0.14,
            0.12,
            "Linear playback of elapsed time · single run · peak MLX allocation",
        )

    movie("runtime", "CPU and Metal · wall-clock replay", 40, speed, 110)


if __name__ == "__main__":
    plot()
