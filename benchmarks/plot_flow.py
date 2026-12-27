"""Common-scale comparison of two exported Energy & leakage datasets."""

import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def compare(folder):
    fig = Figure(figsize=(13, 7.6), facecolor="#0b1321")
    FigureCanvasAgg(fig)
    fg = "#ecf1f8"
    muted = "#acbfd7"
    fig.text(
        0.067,
        0.93,
        "S-bend   /   Where the power goes",
        color=fg,
        size=20,
        weight="bold",
    )
    fig.text(
        0.067,
        0.885,
        "1550 nm     ·     TMz fundamental     ·     40 nm mesh     ·     Identical scales     ·     Arrows show mean power direction",
        color=muted,
        size=11,
    )
    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=[5, 1, 1.3],
        left=0.067,
        right=0.92,
        top=0.795,
        bottom=0.115,
        wspace=0.16,
        hspace=0.43,
    )
    names = ["original", "optimized"]
    data = []
    for name in names:
        with np.load(folder / name / "fields.npz") as f:
            data.append(dict(f))
    peak = max(np.hypot(d["Sx"], d["Sy"]).max() for d in data)
    limit = max(max(abs(d[k]).max() for k in ("top", "bottom")) for d in data)

    def style(ax):
        ax.tick_params(colors=muted, length=0, labelsize=9, pad=5)
        for sp in ax.spines.values():
            sp.set_visible(False)

    for i, (name, d) in enumerate(zip(names, data, strict=True)):
        t = json.loads((folder / name / "balance.json").read_text())
        x, y = d["x"], d["y"]
        dx = t["dx_um"]
        a, b = (t["a"] + 0.5) * dx, (t["b"] + 0.5) * dx
        ax = fig.add_subplot(grid[0, i])
        style(ax)
        ax.set_title(
            ("Original   ·   90°" if not i else "Optimized   ·   45°")
            + f"       |       T  {t['T']:.2%}",
            loc="left",
            color=fg,
            size=13,
            pad=10,
        )
        mag = np.hypot(d["Sx"], d["Sy"])
        im = ax.imshow(
            mag.T,
            extent=(x[0] - dx / 2, x[-1] + dx / 2, y[0] - dx / 2, y[-1] + dx / 2),
            vmin=0,
            vmax=peak,
            cmap="inferno",
            origin="lower",
        )
        eps = d["eps"]
        ax.contour(
            x,
            y,
            eps.T,
            levels=[(eps.max() + eps.min()) / 2],
            colors=["#b3c9e6"],
            linewidths=0.65,
        )
        for pos in (a, b):
            ax.axvline(pos, ls="--", lw=0.8, color="#8da8c8")
        sel = slice(5, None, 11)
        weight = np.where(mag > peak * 0.002, 1 / np.maximum(mag, 1e-14), 0)
        ax.quiver(
            x[sel],
            y[sel],
            (weight * d["Sx"])[sel, sel].T,
            (weight * d["Sy"])[sel, sel].T,
            scale=34,
            angles="xy",
            pivot="middle",
            color="white",
            width=0.0036,
            minlength=0,
        )
        ax.set_xticks([])
        ax.set_ylabel("y (µm)", color=muted)
        side = fig.add_subplot(grid[1, i])
        style(side)
        side.set_title(
            f"Net side outflow   {t['side']:.2%}", loc="left", color=fg, size=11
        )
        side.set_facecolor("#172236")
        strips = side.imshow(
            [d["top"], d["bottom"]],
            extent=(a, b, -0.5, 1.5),
            vmin=-limit,
            vmax=limit,
            cmap="RdBu_r",
            aspect="auto",
            interpolation="nearest",
        )
        side.set_yticks([1, 0], ["Upper", "Lower"])
        side.set_xlim(x[0] - dx / 2, x[-1] + dx / 2)
        side.set_xlabel("x (µm)", color=muted, labelpad=2)
        side.set_xticks([2, 4, 6, 8, 10])
        bar = fig.add_subplot(grid[2, i])
        bar.set_xlim(0, 1)
        bar.set_ylim(-0.9, 1)
        bar.axis("off")
        left = 0
        for key, color in (
            ("T", "#55d9c0"),
            ("side", "#ff9571"),
            ("end_residual", "#749ad5"),
            ("R", "#fefefe"),
        ):
            v = t[key]
            bar.barh(0.1, v, left=left, color=color, height=0.64)
            if v > 0.075:
                bar.text(
                    left + v / 2,
                    0.1,
                    f"{v:.1%}",
                    ha="center",
                    va="center",
                    color="#0b1321",
                    size=9,
                    weight="bold",
                )
            left += v
        bar.text(
            0,
            -0.7,
            f"Reflected  {t['R']:.4%}     ·     Material absorption  0%",
            color=muted,
            size=9,
        )
    for img, rect, title in [
        (im, [0.935, 0.47, 0.011, 0.32], "|S|"),
        (strips, [0.935, 0.29, 0.011, 0.07], "Out"),
    ]:
        cb = fig.colorbar(img, cax=fig.add_axes(rect))
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=muted, labelsize=8, length=0)
        cb.ax.set_title(title, color=muted, fontsize=9)
    for x0, title, color in [
        (0.067, "Guided transmission", "#55d9c0"),
        (0.299, "Net side outflow", "#ff9571"),
        (0.50, "End residual", "#749ad5"),
    ]:
        fig.text(x0, 0.047, "■  " + title, color=color, size=10)
    fig.text(0.694, 0.047, "Flux scales normalized by Pin (µm⁻¹)", color=muted, size=9)
    fig.savefig(folder / "comparison.png", dpi=155)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
