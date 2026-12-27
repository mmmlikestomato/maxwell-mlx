"""Replot stored 2D EMC fields without solving."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from emc import FREQ, geometry

from maxwell_mlx.core import C0_SI

NAVY = "#0b1930"
BLUE = "#235aa5"
TEAL = "#007d72"
ORANGE = "#bc491d"
GHz = C0_SI / 1e7


def label(im, xy, txt, size, color="white"):
    font = ImageFont.truetype(
        str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size
    )
    ImageDraw.Draw(im).text(xy, txt, fill=color, font=font, anchor="lm")


def movie(src, dest, best):
    d = np.load(src / "pulse.npz")
    fields = d["frames"]
    scale = abs(fields).max()
    base = Image.new("RGB", (1224, 570), NAVY)
    label(base, (26, 34), "EMC    /    Pulse propagation", 28)
    label(
        base,
        (26, 70),
        f"2D TMz    •    {GHz * 0.25:.3f} GHz carrier    •    0.5 mm grid    •    50 × 50 mm per view",
        18,
        "#a4cede",
    )
    masks = []
    for i, (design, name) in enumerate(
        zip(
            (None, (1, 0), best),
            ("Open space", "Baseline   /   1 × 8 mm", "Optimized   /   4 × 2 mm"),
            strict=True,
        )
    ):
        label(base, (24 + i * 400, 110), name, 21)
        masks.append(geometry(20, design)[30:-30, 30:-30].T[::-1])
    lut = (matplotlib.colormaps["RdBu_r"](np.linspace(0, 1, 255))[:, :3] * 255).astype(
        "uint8"
    )
    label(base, (24, 545), "Signed Ez   /   common asinh scale", 18)
    base.paste(Image.fromarray(np.repeat(lut[None], 14, axis=0)), (472, 538))
    label(base, (433, 545), "−1", 16)
    label(base, (594, 525), "0", 14)
    label(base, (740, 545), "+1", 16)
    label(base, (920, 545), "Black   /   PEC shield", 18)
    frames = []
    for k, t in enumerate(d["time"]):
        im = base.copy()
        label(im, (1010, 44), f"{t * 1e10 / C0_SI:6.1f} ps", 27, "#81e6da")
        for i, mask in enumerate(masks):
            u = fields[i, k].T[::-1] / scale
            rgb = lut[
                127 + np.rint(127 * np.arcsinh(180 * u) / np.arcsinh(180)).astype(int)
            ]
            rgb[mask] = [8, 14, 24]
            im.paste(
                Image.fromarray(rgb).resize((376, 376), Image.Resampling.NEAREST),
                (24 + 400 * i, 134),
            )
        frames.append(im.quantize(256, dither=Image.Dither.NONE))
    path = dest / "pulse.gif"
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=60,
        loop=0,
        optimize=False,
    )
    with Image.open(path) as gif:
        assert gif.n_frames == len(frames)
        for k in range(len(frames)):
            gif.seek(k)
            gif.load()


def report(src, dest):
    rows = json.loads((src / "shield.json").read_text())
    best = tuple(rows[-1][2])
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "text.color": NAVY,
            "font.size": 11,
        }
    )
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    ref = abs(np.load(src / "free-40-0.25.npy")[160, 220])
    for j, d in enumerate(((1, 0), best)):
        e = np.load(src / f"field-40-0.25-{d[0]}-{d[1]}.npy")
        db = 20 * np.log10(np.maximum(abs(e) / ref, 1e-6))
        db[geometry(40, d)] = np.nan
        art = ax[j].imshow(
            db[60:261, 60:261].T,
            origin="lower",
            extent=(-25, 25, -25, 25),
            vmin=-65,
            vmax=15,
            cmap="inferno",
            interpolation="nearest",
        )
        ax[j].plot([-15, 15, 15, -15, -15], [-15, -15, 15, 15, -15], "w--", lw=0.8)
        ax[j].set(
            title=["Baseline   /   1 × 8 mm", "Optimized   /   4 × 2 mm"][j],
            xlabel="x (mm)",
            ylabel="y (mm)",
        )
    fig.colorbar(art, ax=ax[:2], shrink=0.8, label="|Ez| (dB rel. open field at 15 mm)")
    freq = np.array(FREQ) * GHz
    for j, color in enumerate((ORANGE, TEAL)):
        vals = [r[3] for r in rows if r[0] == 40 and r[2][0] == (1, 4)[j]]
        bars = ax[2].bar(
            np.arange(3) + 0.19 * (2 * j - 1),
            vals,
            0.36,
            color=color,
            label=["Baseline", "Optimized"][j],
        )
        ax[2].bar_label(bars, fmt="%.1f", padding=3)
    ax[2].set(
        xticks=range(3),
        xticklabels=[f"{x:.3f}" for x in freq],
        xlabel="Frequency (GHz)",
        ylabel="Shielding effectiveness (dB)",
        title="RMS on dashed contour",
        ylim=(0, 52),
    )
    ax[2].legend(ncol=2, loc="upper center", frameon=False, fontsize=9)
    fig.suptitle(
        f"Steady fields at {freq[1]:.3f} GHz    /    0.25 mm grid", fontsize=17
    )
    fig.savefig(dest / "shield.png", dpi=135)
    plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    sc = np.load(src / "scan-0.25.npz")
    ax[0].bar(sc["s"] * 10, abs(sc["sparse"]), 0.55, color=TEAL, label="OMP")
    ax[0].scatter(
        sc["truth"] * 10,
        abs(sc["weights"]),
        marker="x",
        s=75,
        color=ORANGE,
        label="True",
    )
    ax[0].set(
        title="Equivalent line sources",
        xlabel="x (mm)",
        ylabel="Relative magnitude",
        ylim=(0, 1.35),
    )
    ax[1].plot(sc["x"] * 10, abs(sc["scans"][-1]), color=BLUE, label="FDFD")
    ax[1].plot(
        sc["x"][::3] * 10,
        abs(sc["predicted"][::3]),
        "o",
        mfc="none",
        color=ORANGE,
        label="Inversion",
    )
    ax[1].set(
        title="Held-out scan at 8 mm", xlabel="x (mm)", ylabel="|Hx| (normalized units)"
    )
    inv = json.loads((src / "inverse.json").read_text())
    for i, (name, col) in enumerate(
        zip(("Complex", "Magnitude", "Phase"), (BLUE, TEAL, ORANGE), strict=True)
    ):
        y = np.median(
            np.array([[t[1] for t in r["noise"][1:]] for r in inv]), axis=(0, 2)
        )[:, i]
        ax[2].semilogy([40, 30, 20, 10, 0], 100 * y, "o-", color=col, label=name)
    ax[2].set(
        title="Noise sensitivity",
        xlabel="Scan SNR (dB)",
        ylabel="Median error in observed quantity (%)",
    )
    for a in ax:
        a.legend(frameon=False, fontsize=9)
        a.grid(alpha=0.15)
    fig.savefig(dest / "inverse.png", dpi=135)
    plt.close(fig)
    movie(src, dest, best)


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
