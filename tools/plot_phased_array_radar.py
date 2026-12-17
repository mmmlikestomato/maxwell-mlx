"""Render static scan figures and a non-interactive beam-scan GIF."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/maxwell-mlx-mpl")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, Wedge
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/phased_array_radar.json"
FIELDS = ROOT / "benchmarks/phased_array_field_frames.npz"
PNG = ROOT / "docs/assets/phased_array_radar.png"
GIF = ROOT / "docs/assets/phased_array_radar_scan.gif"
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def load_data(data_path=DATA, fields_path=FIELDS):
    data = json.loads(Path(data_path).read_text(encoding="utf-8"))
    frames = np.load(fields_path)["frames"].astype(np.float32)
    if frames.ndim != 3 or frames.shape[1:] != (501, 361):
        raise ValueError(f"Unexpected field movie shape {frames.shape}")
    return data, frames


def configure():
    if Path(FONT).exists():
        font = font_manager.FontProperties(fname=FONT)
        plt.rcParams["font.family"] = font.get_name()
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "#fbfcfd",
            "axes.edgecolor": "#d5dce2",
            "axes.labelcolor": "#26323b",
            "text.color": "#1f2933",
            "xtick.color": "#48545e",
            "ytick.color": "#48545e",
            "grid.color": "#dce2e7",
            "grid.linewidth": 0.65,
        }
    )


def draw_geometry(ax, data, show_all=True, active_angle=None):
    meta = data["metadata"]
    x0 = 1.8
    ax.add_patch(
        Wedge((x0, 0), 8.4, -36, 36, facecolor="#35a2a2", alpha=0.055, edgecolor="none", zorder=0)
    )
    for r in (2, 4, 6, 8):
        ax.add_patch(
            Circle(
                (x0, 0), r, fill=False, color="#aeb9c3", lw=0.65, linestyle=(0, (2, 3)), zorder=0
            )
        )
        ax.text(x0 + r, 0.08, f"{r} m", color="#7d8992", fontsize=7.6, ha="right")
    for angle in data["scan_angles_deg"]:
        theta = np.deg2rad(angle)
        alpha = 0.36 if active_angle is None or abs(angle - active_angle) < 0.1 else 0.09
        lw = 1.05 if active_angle is not None and abs(angle - active_angle) < 0.1 else 0.45
        ax.plot(
            [x0, x0 + 8.1 * np.cos(theta)],
            [0, 8.1 * np.sin(theta)],
            color="#168b89",
            alpha=alpha,
            lw=lw,
            zorder=1,
        )
    ax.scatter(
        [x0] * meta["elements"],
        np.linspace(-0.45, 0.45, meta["elements"]),
        s=17,
        marker="s",
        color="#173f56",
        edgecolor="white",
        linewidth=0.25,
        label="16 阵元线阵",
        zorder=4,
    )
    ax.scatter(
        [x0],
        [0],
        s=27,
        marker="D",
        color="#f29a38",
        edgecolor="white",
        linewidth=0.5,
        label="阵列中心",
        zorder=5,
    )
    colors = ("#31a354", "#e67e22", "#7868b2")
    for target, color in zip(data["targets"], colors):
        theta = np.deg2rad(target["angle_deg"])
        tx = x0 + target["range_m"] * np.cos(theta)
        ty = target["range_m"] * np.sin(theta)
        ax.add_patch(
            Circle(
                (tx, ty),
                target["radius_m"],
                facecolor=color,
                alpha=0.8,
                edgecolor="white",
                lw=0.8,
                zorder=4,
            )
        )
        if show_all:
            detection = min(
                data["detections"], key=lambda d: abs(d["angle_deg"] - target["angle_deg"])
            )
            th = np.deg2rad(detection["angle_deg"])
            dx = x0 + detection["range_m"] * np.cos(th)
            dy = detection["range_m"] * np.sin(th)
            ax.scatter(
                [dx],
                [dy],
                s=58,
                marker="o",
                facecolors="none",
                edgecolors="#14212b",
                linewidths=1.15,
                zorder=6,
            )
        ax.annotate(
            f"{target['id']}  {target['angle_deg']:+.0f}°",
            (tx, ty),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8.7,
            color="#1e2933",
            weight="bold",
            zorder=7,
        )
    if active_angle is not None:
        theta = np.deg2rad(active_angle)
        ax.annotate(
            "",
            xy=(x0 + 8.1 * np.cos(theta), 8.1 * np.sin(theta)),
            xytext=(x0, 0),
            arrowprops={"arrowstyle": "-|>", "lw": 2.5, "color": "#e74c3c", "mutation_scale": 11},
            zorder=8,
        )
    ax.set_xlim(0, 10.7)
    ax.set_ylim(-5.1, 5.1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x 位置（米）")
    ax.set_ylabel("y 位置（米）")
    ax.grid(alpha=0.22)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8)


def draw_scan_markers(ax, data, through_angle=None):
    artists = []
    for target in data["targets"]:
        if through_angle is not None and target["angle_deg"] > through_angle + 1e-6:
            continue
        det = min(data["detections"], key=lambda d: abs(d["angle_deg"] - target["angle_deg"]))
        artists.append(
            ax.scatter(
                target["range_m"],
                target["angle_deg"],
                marker="x",
                s=48,
                linewidth=1.5,
                color="#49dc9e",
                zorder=4,
            )
        )
        artists.append(
            ax.scatter(
                det["range_m"],
                det["angle_deg"],
                marker="o",
                s=48,
                facecolors="none",
                edgecolors="white",
                linewidth=1.4,
                zorder=5,
            )
        )
    return artists


def draw_map(ax, data, db=None, current_angle=None, show_through_angle=None):
    angles = np.asarray(data["scan_angles_deg"])
    ranges = np.asarray(data["range_bins_m"])
    if db is None:
        db = np.asarray(data["relative_db"])
    image = ax.imshow(
        db,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=[ranges[0] - 0.025, ranges[-1] + 0.025, angles[0] - 2, angles[-1] + 2],
        cmap="magma",
        vmin=-30,
        vmax=0,
        rasterized=True,
    )
    draw_scan_markers(ax, data, show_through_angle)
    if current_angle is not None:
        ax.axhline(current_angle, color="white", lw=1.1, alpha=0.9)
    ax.set_xlabel("斜距（米）")
    ax.set_ylabel("扫描角（度）")
    ax.set_yticks(np.arange(-36, 37, 12))
    ax.set_xticks(np.arange(4, 8.51, 0.5))
    ax.grid(alpha=0.13)
    return image


def render_static(data, frames, png_path=PNG):
    configure()
    db = np.asarray(data["relative_db"], dtype=float)
    det = data["detections"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.5), gridspec_kw={"height_ratios": [1, 1.02]})
    fig.suptitle("相控阵雷达 · 脉冲波束扫描与目标定位", fontsize=18, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.947,
        "2.0 GHz   ·   16 阵元   ·   TMz FDTD   ·   1001 × 721   ·   19 个扫描角",
        ha="center",
        fontsize=9.5,
        color="#64727e",
    )
    fig.subplots_adjust(left=0.075, right=0.93, bottom=0.075, top=0.89, wspace=0.32, hspace=0.32)
    ax = axes[0, 0]
    draw_geometry(ax, data)
    ax.set_title("(a) 阵列沿角度扫描", loc="left", fontsize=12, fontweight="bold")
    ax.text(
        0.02,
        0.02,
        "实心圆：目标　空心圆：估计位置",
        transform=ax.transAxes,
        fontsize=8.3,
        color="#53616c",
    )
    ax = axes[0, 1]
    im = draw_map(ax, data, db)
    ax.set_title("(b) 回波距离–方位图", loc="left", fontsize=12, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, pad=0.025, fraction=0.04)
    cb.set_label("归一化回波幅度（dB）")
    ax.text(
        0.02,
        0.02,
        "× 设定位置　○ 检测峰值",
        transform=ax.transAxes,
        fontsize=8.3,
        color="white",
        bbox={
            "boxstyle": "round,pad=.25",
            "facecolor": "#16121a",
            "alpha": 0.65,
            "edgecolor": "none",
        },
    )
    ax = axes[1, 0]
    pulse_peak_ns = float(5 * data["metadata"]["pulse_sigma_ns"])
    target_range = float(next(t["range_m"] for t in data["targets"] if t["id"] == "B"))
    target_time_ns = pulse_peak_ns + target_range / 0.299792458
    frame_stride_ns = 32 * data["metadata"]["dt_ns"]
    index = round(target_time_ns / frame_stride_ns)
    field = frames[index]
    vmax = float(np.percentile(np.abs(field), 99.7))
    field_im = ax.imshow(
        field.T,
        origin="lower",
        extent=[0, 15, -5.4, 5.4],
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        rasterized=True,
    )
    draw_geometry_overlay(ax, data)
    t = (index * 32 + 1) * data["metadata"]["dt_ns"]
    ax.set_xlim(0, 10.2)
    ax.set_ylim(-4.4, 4.4)
    ax.set_aspect("equal")
    ax.set_xlabel("x 位置（米）")
    ax.set_ylabel("y 位置（米）")
    ax.set_title(f"(c) 0° 发射的电场快照 · {t:.1f} ns", loc="left", fontsize=12, fontweight="bold")
    cb = fig.colorbar(field_im, ax=ax, pad=0.025, fraction=0.04)
    cb.set_label("$E_z$（相对幅度）")
    ax = axes[1, 1]
    angles = np.asarray(data["scan_angles_deg"])
    ranges = np.asarray(data["range_bins_m"])
    colors = ("#31a354", "#e67e22", "#7868b2")
    for target, color in zip(data["targets"], colors):
        detection = min(det, key=lambda d: abs(d["angle_deg"] - target["angle_deg"]))
        ai = int(np.argmin(np.abs(angles - detection["angle_deg"])))
        ax.plot(
            ranges, db[ai], color=color, lw=1.8, label=f"{target['id']} · 扫描 {angles[ai]:+.0f}°"
        )
        ax.axvline(target["range_m"], color=color, lw=0.85, alpha=0.35, linestyle="--")
        ax.scatter(
            [detection["range_m"]],
            [detection["relative_db"]],
            color=color,
            s=30,
            edgecolor="white",
            linewidth=0.5,
            zorder=5,
        )
    ax.set_xlim(4, 8.5)
    ax.set_ylim(-30, 2)
    ax.set_xlabel("斜距（米）")
    ax.set_ylabel("归一化回波幅度（dB）")
    ax.set_title("(d) 三个目标方向的距离剖面", loc="left", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.45)
    ax.legend(loc="lower left", frameon=True, fontsize=8.5)
    fig.savefig(png_path, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_geometry_overlay(ax, data):
    x0 = 1.8
    ax.scatter(
        [x0] * 16,
        np.linspace(-0.45, 0.45, 16),
        s=8,
        marker="s",
        color="white",
        edgecolor="#183547",
        linewidth=0.4,
        zorder=5,
    )
    for target, color in zip(data["targets"], ("#31a354", "#e67e22", "#7868b2")):
        t = np.deg2rad(target["angle_deg"])
        x = x0 + target["range_m"] * np.cos(t)
        y = target["range_m"] * np.sin(t)
        ax.add_patch(
            Circle((x, y), target["radius_m"], fill=False, edgecolor=color, lw=1.1, zorder=5)
        )


def render_gif(data, gif_path=GIF):
    configure()
    angles = np.asarray(data["scan_angles_deg"])
    source_db = np.asarray(data["relative_db"], dtype=float)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.65), layout="constrained")
    ax1 = left
    draw_geometry(ax1, data, show_all=False, active_angle=None)
    ax1.set_title("相控阵逐角发射与接收", loc="left", fontsize=12, fontweight="bold")
    ax2 = right
    floor = np.full_like(source_db, -30.0)
    image = draw_map(
        ax2, data, floor, current_angle=float(angles[0]), show_through_angle=float(angles[0])
    )
    scan_markers = []
    ax2.set_title("距离–方位回波图逐行形成", loc="left", fontsize=12, fontweight="bold")
    fig.suptitle("波束扫描　 /　 2.0 GHz　 /　 16 阵元", fontsize=15, fontweight="bold")
    fig.canvas.draw()
    frames = []
    scan_line = ax2.lines[-1]
    for i, angle in enumerate(angles):
        ax1.clear()
        draw_geometry(ax1, data, show_all=False, active_angle=float(angle))
        ax1.set_title("相控阵逐角发射与接收", loc="left", fontsize=12, fontweight="bold")
        ax1.text(
            0.04,
            0.96,
            f"扫描角　{angle:+.0f}°",
            transform=ax1.transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox={
                "boxstyle": "round,pad=.3",
                "facecolor": "white",
                "alpha": 0.88,
                "edgecolor": "none",
            },
        )
        updated = floor.copy()
        updated[: i + 1] = source_db[: i + 1]
        image.set_data(updated)
        for marker in scan_markers:
            marker.remove()
        scan_markers = draw_scan_markers(ax2, data, through_angle=float(angle))
        scan_line.remove()
        scan_line = ax2.axhline(angle, color="white", lw=1.2)
        ax2.set_title(
            f"距离–方位回波图　·　{angle:+.0f}°", loc="left", fontsize=12, fontweight="bold"
        )
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        frames.append(Image.fromarray(rgb))
    # Use one palette for every frame and retain the categorical target colors.
    accents = [
        "#ffffff",
        "#fbfcfd",
        "#1f2933",
        "#64727e",
        "#173f56",
        "#31a354",
        "#e67e22",
        "#7868b2",
        "#49dc9e",
        "#e74c3c",
        "#168b89",
        "#aeb9c3",
        "#48545e",
        "#000000",
        "#dce2e7",
        "#f29a38",
        "#f5f5f5",
        "#6d344c",
    ]
    cmap = plt.get_cmap("magma")
    colors = [
        tuple((np.asarray(cmap(x)[:3]) * 255).astype(np.uint8)) for x in np.linspace(0, 1, 220)
    ]
    colors.extend(tuple(bytes.fromhex(c.lstrip("#"))) for c in accents)
    flat = [channel for color in colors for channel in color]
    flat.extend([0] * (768 - len(flat)))
    palette = Image.new("P", (16, 16))
    palette.putpalette(flat)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=230,
        loop=0,
        optimize=True,
        disposal=2,
    )
    plt.close(fig)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--frames", type=Path, default=FIELDS)
    parser.add_argument("--png", type=Path, default=PNG)
    parser.add_argument("--gif", type=Path, default=GIF)
    args = parser.parse_args()
    if not args.data.exists() or not args.frames.exists():
        raise FileNotFoundError("Run examples/06_phased_array_radar.py first.")
    data, frames = load_data(args.data, args.frames)
    args.png.parent.mkdir(parents=True, exist_ok=True)
    args.gif.parent.mkdir(parents=True, exist_ok=True)
    render_static(data, frames, args.png)
    render_gif(data, args.gif)
    print(args.png)
    print(args.gif)


if __name__ == "__main__":
    main()
