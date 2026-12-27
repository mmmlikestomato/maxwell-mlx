"""Generate publication-grade figures (vector PDF + 300 dpi PNG) for the CPC manuscript."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/cpc/figures"

# Clean Elsevier / CPC typography
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

COLORS = {
    "metal_tiled": "#0B5563",
    "mlx_metal": "#2E86AB",
    "jax_cpu": "#E07A5F",
    "mlx_cpu": "#7D8597",
    "numpy_cpu": "#B5BDC8",
}


def make_fig1_perf() -> None:
    rows = json.loads((ROOT / "docs/devlog/cpc01_data/perf_scaling.json").read_text())
    grids = [128, 256, 512, 1024]
    x = np.arange(len(grids))
    labels = [f"{n}²" for n in grids]

    def lookup(npml: int, engine: str, key: str) -> list[float]:
        out = []
        for n in grids:
            match = [r for r in rows if r["npml"] == npml and r["engine"] == engine and r["nx"] == n]
            out.append(float(match[0][key]) if match else np.nan)
        return out

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.65))

    # (a) PEC throughput
    ax = axes[0]
    handles, legend_labels = [], []
    for eng, lab, ls, mk in [
        ("metal_tiled", "Metal Tiled (ours)", "-", "o"),
        ("jax_cpu", "JAX CPU (const. vac.)", "--", "s"),
        ("mlx_metal", "MLX Metal (compiled)", "-", "^"),
        ("mlx_cpu", "MLX CPU", ":", "d"),
        ("numpy_cpu", "NumPy CPU", ":", "v"),
    ]:
        (line,) = ax.plot(x, lookup(0, eng, "mcells_per_s"), ls=ls, marker=mk, ms=4.5, lw=1.6, color=COLORS[eng], label=lab)
        handles.append(line)
        legend_labels.append(lab)
    ax.set_title("(a) PEC Throughput (npml=0)")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Grid size (cells)")
    ax.set_ylabel("Throughput (Mcells/s)")
    ax.set_ylim(0, 4650)
    ax.grid(axis="y", alpha=0.25)

    # (b) CPML throughput
    ax = axes[1]
    for eng, lab, ls, mk in [
        ("metal_tiled", "Metal Tiled (ours)", "-", "o"),
        ("mlx_metal", "MLX Metal (compiled)", "-", "^"),
        ("mlx_cpu", "MLX CPU", ":", "d"),
    ]:
        ax.plot(x, lookup(16, eng, "mcells_per_s"), ls=ls, marker=mk, ms=4.5, lw=1.6, color=COLORS[eng], label=lab)
    ax.set_title("(b) CPML Throughput (npml=16)")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Grid size (cells)")
    ax.set_ylim(0, 4150)
    ax.grid(axis="y", alpha=0.25)

    # (c) CPML MLX peak memory
    ax = axes[2]
    w = 0.36
    m_std = lookup(16, "mlx_metal", "mlx_peak_mib")
    m_til = lookup(16, "metal_tiled", "mlx_peak_mib")
    ax.bar(x - w / 2, m_std, width=w, color=COLORS["mlx_metal"], label="MLX Metal")
    ax.bar(x + w / 2, m_til, width=w, color=COLORS["metal_tiled"], label="Metal Tiled")
    ax.set_title("(c) CPML MLX Peak Memory")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Grid size (cells)")
    ax.set_ylabel("Peak MLX memory (MiB)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left")

    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.48, 1.07),
        ncol=5,
        frameon=False,
        fontsize=7.3,
        columnspacing=1.2,
    )
    fig.tight_layout(w_pad=1.6, rect=(0, 0, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1_perf_scaling.{ext}")
    plt.close(fig)


def make_fig2_cross_validation() -> None:
    summary = json.loads((ROOT / "docs/devlog/cpc01_data/cross_summary.json").read_text())
    native = json.loads((ROOT / "tmp/cpc01/cross/native.json").read_text())
    cev = json.loads((ROOT / "tmp/cpc01/cross/ceviche.json").read_text())

    # Align Ceviche gradient by |alpha|^2 from vacuum calibration
    alpha_abs = summary["vacuum_source_scale_abs"]
    g_n = np.asarray(native["grad_eps"], dtype=np.float64).ravel()
    g_c = np.asarray(cev["grad_eps"], dtype=np.float64).ravel() * (alpha_abs**2)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75))

    # (a) Error summary bar chart (percent)
    ax = axes[0]
    names = ["Vacuum\nfield", "Total\nfield", "Scattered\nfield", "Objective\nJ", "Adjoint\ngrad."]
    errs = [
        summary["vacuum_field_rel_l2"] * 100,
        summary["total_field_rel_l2"] * 100,
        summary["scattered_field_rel_l2"] * 100,
        summary["objective_rel_err"] * 100,
        summary["grad_rel_l2"] * 100,
    ]
    bars = ax.bar(np.arange(len(names)), errs, color=["#2E86AB", "#2E86AB", "#0B5563", "#E07A5F", "#0B5563"], width=0.58)
    for b, v in zip(bars, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(np.arange(len(names)), names, fontsize=7.4)
    ax.set_ylabel("Relative error vs. Ceviche (%)")
    ax.set_ylim(0, max(errs) * 1.25)
    ax.set_title("(a) Open-Boundary CPML vs. SC-PML")
    ax.grid(axis="y", alpha=0.25)

    # (b) 196-cell adjoint gradient scatter (zoomed to data range)
    ax = axes[1]
    scale = 1e6
    lo = min(np.min(g_n), np.min(g_c)) * scale - 0.025
    hi = max(np.max(g_n), np.max(g_c)) * scale + 0.025
    ax.plot([lo, hi], [lo, hi], "--", color="#7D8597", lw=1.0, label="y = x ideal")
    ax.scatter(g_c * scale, g_n * scale, s=16, alpha=0.85, color="#0B5563", edgecolors="none", label="196 design cells")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Ceviche FDFD adjoint ($\times 10^{-6}$)")
    ax.set_ylabel(r"Reverse-recon. Metal adjoint ($\times 10^{-6}$)")
    ax.set_title(
        f"(b) Adjoint Gradient (cos = {summary['grad_cosine_similarity']:.8f})"
    )
    ax.text(
        0.04,
        0.84,
        f"rel. L2 = {summary['grad_rel_l2']*100:.2f}%\nmem. = {summary['memory_reduction_ratio']:.1f}× lower",
        transform=ax.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CBD5E1", alpha=0.9),
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower right")

    fig.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig2_cross_validation.{ext}")
    plt.close(fig)


def make_fig3_weak_mode() -> None:
    w = json.loads((ROOT / "docs/devlog/14_data/windows.json").read_text())
    # Extract tol=1e-5 groups
    groups = [g for g in w["groups"] if abs(g["tol"] - 1e-5) < 1e-12]
    noises = [1e-5, 1e-4, 3e-4]
    starts = [0.0, 0.35, 0.65]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65))

    # (a) Physical vs local error across window starts
    ax = axes[0]
    x = np.arange(len(starts))
    colors = ["#2E86AB", "#E07A5F", "#9E2A2B"]
    for noise, col in zip(noises, colors):
        vals = []
        for st in starts:
            g = [gg for gg in groups if abs(gg["noise"] - noise) < 1e-12 and abs(gg["start"] - st) < 1e-12][0]
            phys = [t["implicit"]["physical"] for t in g["trials"] if t.get("implicit") and t["implicit"].get("physical") is not None]
            vals.append(np.median(phys) * 100.0)
        ax.plot(x, vals, marker="o", ms=5, lw=1.6, color=col, label=rf"$\sigma = {noise:.0e}$")
    ax.axhline(2.0, ls="--", lw=0.9, color="#7D8597", label="2% target")
    ax.set_xticks(x, ["0% (400 pts)", "35% (260 pts)", "65% (140 pts)"])
    ax.set_yscale("log")
    ax.set_ylim(0.5, 220)
    ax.set_xlabel("Fitting window start (retained samples)")
    ax.set_ylabel("Median physical error (%)")
    ax.set_title("(a) Window Truncation Inflates Physical Error")
    ax.grid(axis="y", which="both", alpha=0.22)
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=7.0)

    # (b) Nested-window consistency screening fails (Experiment 15 counts)
    ax = axes[1]
    cats = [r"$\sigma = 10^{-5}$", r"$\sigma = 10^{-4}$"]
    xx = np.arange(len(cats))
    ww = 0.28
    unfiltered = [116 / 192 * 100, 11 / 192 * 100]
    screened = [46 / 80 * 100, 0 / 10 * 100]
    ax.bar(xx - ww / 2, unfiltered, width=ww, color="#7D8597", label="Unfiltered (<2% err)")
    ax.bar(xx + ww / 2, screened, width=ww, color="#E07A5F", label="Nested-window passed")
    for i, (u, s) in enumerate(zip(unfiltered, screened)):
        ax.text(i - ww / 2, u + 1.5, f"{u:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + ww / 2, s + 1.5, f"{s:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xx, cats)
    ax.set_ylim(0, 78)
    ax.set_ylabel("True reliability rate (%)")
    ax.set_title("(b) Nested-Window Agreement Fails")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig3_weak_mode_sensitivity.{ext}")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_fig1_perf()
    make_fig2_cross_validation()
    make_fig3_weak_mode()
    print("Generated CPC figures in", OUT)


if __name__ == "__main__":
    main()
