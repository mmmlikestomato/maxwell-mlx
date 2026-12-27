"""Render the seven experiments from numerical records, never from existing GIFs."""

import json
import runpy
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from maxwell_mlx import io
from maxwell_mlx.core import C0_SI

root = Path(__file__).resolve().parents[1]
ink = "#132d46"
blue = "#1769bd"
orange = "#c35422"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#acbfcc",
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
    }
)


def render(out, key, title, labels, draw, delay):
    frames = []
    for i, label in enumerate(labels):
        fig = plt.figure(figsize=(9.6, 5.4), dpi=100, facecolor="#f6f9fc")
        fig.text(
            0.066,
            0.918,
            f"MAXWELL  /  MLX     •     {key[:2]}     /     2D ELECTROMAGNETICS",
            color=blue,
            weight="bold",
            fontsize=10,
        )
        fig.text(0.066, 0.84, title, weight="bold", fontsize=20)
        fig.text(0.94, 0.85, label, ha="right", fontsize=12, weight="bold", color=blue)
        left = fig.add_axes([0.075, 0.202, 0.36, 0.53])
        right = fig.add_axes([0.595, 0.202, 0.345, 0.53])
        draw(i, left, right)
        fig.add_artist(plt.Rectangle((0.066, 0.058), 0.79, 0.009, color="#dce6ef"))
        fig.add_artist(
            plt.Rectangle(
                (0.066, 0.058), 0.79 * (i + 1) / len(labels), 0.009, color=blue
            )
        )
        fig.text(
            0.94,
            0.051,
            f"{i + 1:02} / {len(labels):02}",
            ha="right",
            weight="bold",
            fontsize=9,
        )
        fig.canvas.draw()
        frames.append(
            Image.fromarray(
                np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            ).quantize(256)
        )
        plt.close(fig)
    path = out / (key + ".gif")
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=[delay] * (len(frames) - 1) + [max(delay, 1300)],
        loop=0,
        disposal=2,
        optimize=False,
    )
    with Image.open(path) as im:
        assert im.n_frames == len(labels)
        for j in range(im.n_frames):
            im.seek(j)
            im.load()
    print(path, len(labels), flush=True)


def heat(
    ax,
    z,
    d,
    title,
    unit="µm",
    cmap="RdBu_r",
    bounds=(-1, 1),
    mask=None,
    aspect="equal",
    extent=None,
):
    x, y = [np.arange(n) * d for n in z.shape]
    im = ax.imshow(
        z.T,
        origin="lower",
        extent=extent or (-d / 2, x[-1] + d / 2, -d / 2, y[-1] + d / 2),
        aspect=aspect,
        cmap=cmap,
        vmin=bounds[0],
        vmax=bounds[1],
        interpolation="nearest",
    )
    ax.set(title=title, xlabel=f"x [{unit}]", ylabel=f"y [{unit}]")
    if mask is not None:
        ax.contour(x, y, mask.T, levels=[0.5], linewidths=0.9, colors=ink)
    ax.figure.colorbar(im, ax=ax, fraction=0.042, pad=0.03)


def curve(ax, x, y, i, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.18)
    ax.plot(x, y, alpha=0.18, color=blue)
    ax.plot(x[: i + 1], y[: i + 1], color=blue, lw=2)
    ax.scatter(x[i], y[i], color=orange, zorder=5)


def run(base, data, out):
    out.mkdir(parents=True)
    v, c, air, plate = [
        io.load(base / "verified" / k) for k in ("vacuum", "cylinder", "air", "plate")
    ]
    peak = max(abs(a).max() for a in (*v.snapshots, *c.snapshots))

    def waves(i, a, b):
        heat(a, v.snapshots[i] / peak, 0.04, "Vacuum · Ez / peak")
        heat(
            b,
            c.snapshots[i] / peak,
            0.04,
            "Dielectric · Ez / peak",
            mask=c.materials["eps_r"] > 1,
        )

    render(
        out,
        "00_scattering",
        "Scattering by a cylinder",
        [f"{t * 1e9 / C0_SI:.2f} fs" for t in c.time[c.snapshot_steps]],
        waves,
        120,
    )
    h = np.load(data / "bend.npz")
    eps, ez, steps, trans = [h[k] for k in ("eps", "ez", "steps", "trans")]
    peak = abs(ez).max()

    def bend(i, a, b):
        heat(a, ez[i] / peak, 0.04, "Ez / peak · step 460", mask=eps[i] > 4.5)
        curve(
            b,
            steps,
            trans,
            i,
            f"Transmission   {trans[i]:.2f}%",
            "Iteration",
            "Transmission [%]",
        )
        b.set_ylim(0, 105)

    render(
        out,
        "01_bend",
        "Optimizing a 90° bend",
        [f"Iteration {s}" for s in steps[:-1]] + ["Binary design"],
        bend,
        260,
    )
    h = np.load(data / "split.npz")
    tiles, scores, counts = [h[k] for k in ("tiles", "score", "evals")]
    idx = [*range(0, len(scores) - 1, 10), len(scores) - 1]
    assert len(idx) == len(tiles)

    def split(i, a, b):
        heat(
            a,
            tiles[i],
            0.1,
            "Design region · silicon fraction",
            cmap="Greys",
            bounds=(0, 1),
        )
        curve(
            b,
            counts,
            scores,
            idx[i],
            "Robust search",
            "Evaluations",
            "Objective [a.u.]",
        )

    render(
        out,
        "02_splitter",
        "Designing a 50:50 splitter",
        [f"{counts[j]} evaluations" for j in idx],
        split,
        420,
    )
    rows = json.loads(
        (base / "legacy/benchmarks/phase4_highq_extrap.json").read_text()
    )["part_a_mlx_cavity"]["rows"]
    x = [r["t_over_tau"] for r in rows]

    def cavity(i, a, b):
        for ax, keys, title in [
            (a, ["err_s_direct"], "Truncated response"),
            (b, ["err_grad_direct", "err_grad_extrap"], "Sensitivity"),
        ]:
            ax.set(
                yscale="log",
                ylim=(1e-5, 2),
                xlim=(0, 7),
                xlabel="Record length [τ]",
                ylabel="Relative error",
                title=title,
            )
            ax.grid(alpha=0.2)
            for k, color, label in zip(
                keys, [blue, orange], ["Direct", "Extrapolated"], strict=False
            ):
                ax.plot(
                    x[: i + 1],
                    [r[k] for r in rows[: i + 1]],
                    "o-",
                    color=color,
                    label=label,
                )
            ax.legend(loc="lower left")

    render(
        out,
        "03_cavity",
        "High-Q cavity convergence",
        [f"{n:.1f} τ" for n in x],
        cavity,
        640,
    )
    wifi = runpy.run_path(str(next((root / "examples").glob("04_*.py"))))
    h = np.load(base / "wifi/fields.npz")
    ref = wifi["reference"](h["air"])
    keys = [*wifi["PTS"], "closed"]
    winner = json.loads((base / "wifi/results.json").read_text())["winner"]

    def router(i, a, b):
        k = keys[i]
        maps = wifi["db_map"](h[k], ref)
        for ax, m, f in zip((a, b), maps, wifi["GHZ"]):
            heat(
                ax,
                m,
                0.02,
                f"{f:g} GHz · relative power [dB]",
                "m",
                "viridis",
                (-30, 5),
            )
            for x0, y0, x1, y1 in wifi["WALLS"] + (
                [wifi["DOOR"]] if k == "closed" else []
            ):
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color=ink))
            ax.scatter(
                *wifi["PTS"][winner if k == "closed" else k],
                marker="*",
                c="white",
                edgecolors=ink,
                s=135,
            )

    render(
        out,
        "04_wifi",
        "Wi-Fi coverage",
        [f"Router {k}  /  open" for k in keys[:-1]] + [f"Router {winner}  /  closed"],
        router,
        1100,
    )
    signal = plate.monitors["rx"].values - air.monitors["rx"].values
    t = plate.time * 1e9 / C0_SI
    peak = max(abs(z - w).max() for z, w in zip(plate.snapshots, air.snapshots))

    def radar(i, a, b):
        heat(
            a,
            (plate.snapshots[i] - air.snapshots[i]) / peak,
            0.02,
            "Scattered Ez / peak",
            "m",
            mask=plate.materials["sigma_e"] > 0,
        )
        a.scatter(0.92, 1.8, c=orange, s=25)
        curve(
            b,
            t,
            signal * 1e6,
            plate.snapshot_steps[i],
            "Received echo",
            "Sample time [ns]",
            "Scattered Ez [10⁻⁶ a.u.]",
        )

    ids = [j for j, k in enumerate(plate.snapshot_steps) if 13 <= t[k] <= 40]
    render(
        out,
        "05_echo",
        "Pulse radar · 4 m plate",
        [f"{t[plate.snapshot_steps[j]]:.2f} ns" for j in ids],
        lambda i, a, b: radar(ids[i], a, b),
        90,
    )
    scan = json.loads((base / "scan/result.json").read_text())
    db = np.array(scan["relative_db"])
    angles = scan["scan_angles_deg"]
    ranges = scan["range_bins_m"]

    def array(i, a, b):
        z = db.copy()
        z[i + 1 :] = np.nan
        heat(
            a,
            z.T,
            1,
            "Scan · relative amplitude [dB]",
            cmap="viridis",
            bounds=(-40, 0),
            aspect="auto",
            extent=(ranges[0] - 0.025, ranges[-1] + 0.025, -38, 38),
        )
        a.set(xlabel="Range [m]", ylabel="Bearing [°]")
        a.axhline(angles[i], color=orange, lw=1)
        b.plot(ranges, db[i], color=blue)
        b.axhline(-22, ls="--", color=orange, label="−22 dB threshold")
        b.set(
            title="Current beam",
            xlabel="Range [m]",
            ylabel="Relative amplitude [dB]",
            ylim=(-55, 2),
        )
        b.legend(loc="lower right")

    render(
        out,
        "06_array",
        "Phased-array radar",
        [f"Bearing {a:+g}°" for a in angles],
        array,
        310,
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
