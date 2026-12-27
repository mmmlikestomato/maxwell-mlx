"""Free-space TMz line arrays using the outgoing 2D Green function."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import hankel2

from maxwell_mlx.core import C0_SI

F = 2.45e9
L = C0_SI / F
K = 2 * np.pi / L


def unit(deg):
    r = np.deg2rad(deg)
    return np.stack((np.cos(r), np.sin(r)), axis=-1)


def layouts():
    # Build open arrays by walking seven equal chords.
    for name, angles in [
        ("Linear", [90] * 7),
        ("V shape", [50] * 3 + [90] + [130] * 3),
        ("Arc", np.linspace(30, 150, 7)),
    ]:
        points = np.vstack(([0, 0], np.cumsum(unit(angles) * L / 2, axis=0)))
        yield name, points - points.mean(axis=0)
    yield "Ring", unit(np.arange(8) * 45) * L / (4 * np.sin(np.pi / 8))


def field(x, y, points):
    # e^(+i wt), suppressed common coefficient, exclude singular centres.
    result = np.zeros(np.broadcast(x, y).shape, complex)
    for (a, b), w in zip(points, np.exp(-1j * K * (points @ unit(20)))):
        distance = np.hypot(x - a, y - b)
        result += w * hankel2(0, K * np.maximum(distance, 0.0025))
    return result


def pattern(points, deg):
    phase = (unit(deg) - unit(20)) @ points.T
    return abs(np.exp(1j * K * phase).mean(axis=-1)) ** 2


def main(out):
    import matplotlib.pyplot as plt
    from PIL import Image

    out.mkdir(parents=True)
    axis = np.linspace(-1.5, 1.5, 601)
    fig, axs = plt.subplots(2, 2, figsize=(11, 11), facecolor="#f6f9fc")
    fig.subplots_adjust(
        left=0.075, right=0.915, top=0.876, bottom=0.058, wspace=0.17, hspace=0.21
    )
    fig.text(
        0.075,
        0.958,
        "MAXWELL   /   2.45 GHz     •     8 ELEMENTS     /     FREE SPACE",
        color="#1769bd",
        weight="bold",
    )
    fig.text(
        0.075,
        0.906,
        "Four arrays, one steering angle",
        fontsize=23,
        weight="bold",
        color="#132d46",
    )
    tag = fig.text(
        0.95, 0.91, "", ha="right", color="#1769bd", fontsize=13, weight="bold"
    )
    records = []
    fields = []
    images = []
    t = np.linspace(-80, 120, 20001)
    for ax, (name, p) in zip(axs.flat, layouts()):
        f = field(axis[None, :], axis[:, None], p)
        fields.append(f)
        power = pattern(p, t)
        width = t[(t > 20) & (power < 0.5)][0] - t[(t < 20) & (power < 0.5)][-1]
        for i, ((x, y), phase) in enumerate(
            zip(p, np.angle(np.exp(-1j * K * (p @ unit(20))), deg=True))
        ):
            records.append(f"{name},{i + 1},{x:.8f},{y:.8f},{phase:.5f},{width:.2f}")
        images.append(
            ax.imshow(
                f.real,
                origin="lower",
                extent=(-1.5025, 1.5025) * 2,
                cmap="RdBu_r",
                vmin=-1,
                vmax=1,
            )
        )
        ax.scatter(*p.T, s=22, c="#ffbc38", edgecolors="#122437", linewidths=0.85)
        ax.set(
            xlabel="x (m)",
            ylabel="y (m)",
            xticks=np.arange(-1.5, 1.6, 0.5),
            yticks=np.arange(-1.5, 1.6, 0.5),
        )
        ax.tick_params(labelsize=8)
        ax.set_title(name, loc="left", color="#132d46", weight="bold")
        ax.set_title(f"HPBW  {width:.2f}°", loc="right", fontsize=10, color="#1769bd")
    scale = np.max(np.abs(fields))
    cb = fig.colorbar(images[0], cax=fig.add_axes([0.931, 0.268, 0.014, 0.42]))
    frames = []
    for j in range(-1, 20):
        for im, f in zip(images, fields):
            if j < 0:
                im.set_cmap("viridis")
                im.set_clim(-40, 0)
                im.set_data(20 * np.log10(np.maximum(abs(f) / scale, 1e-6)))
            else:
                im.set_cmap("RdBu_r")
                im.set_clim(-1, 1)
                im.set_data((f * np.exp(2j * np.pi * j / 20)).real / scale)
        if j < 0:
            tag.set_text("+20°   /   3 m × 3 m")
            cb.set_label("|Ez| relative to shared peak (dB)")
            fig.savefig(out / "fields.png", dpi=160)
            continue
        tag.set_text(f"+20°   /   {j / F / 20 * 1e12:.0f} ps")
        cb.set_label("Ez / shared peak")
        fig.canvas.draw()
        frames.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))
            .convert("RGB")
            .quantize(256)
        )
    frames[0].save(
        out / "wave.gif", save_all=True, append_images=frames[1:], loop=0, duration=90
    )
    (out / "geometry.csv").write_text(
        "shape,id,x_m,y_m,phase_deg,hpbw_deg\n" + "\n".join(records) + "\n"
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
