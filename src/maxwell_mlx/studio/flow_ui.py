"""Steady-state energy dashboard for Studio."""

import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from .flow import worker


def draw(fig, colors, t, f):
    """Render only physical cells and mark the flux integration surfaces."""
    fig.clear()
    fig.set_facecolor(colors["base"])
    x, y = f["x"], f["y"]
    dx = t["dx_um"]
    a, b = (t["a"] + 0.5) * dx, (t["b"] + 0.5) * dx
    grid = fig.add_gridspec(
        2, 2, left=0.064, right=0.942, bottom=0.092, top=0.93, hspace=0.46, wspace=0.31
    )
    ink = colors["text"]

    def style(ax, title):
        ax.set_title(title, loc="left", color=ink, fontsize=10, pad=9)
        ax.tick_params(colors=colors["sub"], labelsize=8, length=2)
        ax.set_xlabel("x (µm)", color=ink, fontsize=8, labelpad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)

    def heat(ax, z, cmap, lo, hi, title, ys):
        style(ax, title)
        im = ax.imshow(
            z.T,
            origin="lower",
            extent=[x[0] - dx / 2, x[-1] + dx / 2, ys[0] - dx / 2, ys[-1] + dx / 2],
            vmin=lo,
            vmax=hi,
            cmap=cmap,
            interpolation="nearest",
            aspect="equal",
        )
        ax.set_ylabel("y (µm)", color=ink, fontsize=8, labelpad=2)
        eps = f["eps"]
        ax.contour(
            x,
            y,
            eps.T,
            levels=[(eps.min() + eps.max()) / 2],
            colors=["#93adbd"],
            linewidths=0.6,
        )
        for pos in (a, b):
            ax.axvline(pos, ls="--", color="#a1b4c6", lw=0.8)
        bar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.022)
        bar.ax.tick_params(colors=colors["sub"], labelsize=7, length=2)
        bar.outline.set_visible(False)

    z = f["Ez"].real
    hi = max(1e-14, float(abs(z).max()))
    heat(
        fig.add_subplot(grid[0, 0]),
        z,
        "RdBu_r",
        -hi,
        hi,
        "Electric field    ·    Re Ez   (a.u.)",
        y,
    )
    heat(
        fig.add_subplot(grid[0, 1]),
        f["energy"],
        "inferno",
        0,
        f["energy"].max(),
        "Mean energy density    ·    ⟨u⟩ / Pin",
        y,
    )
    ax = fig.add_subplot(grid[1, 0])
    sx, sy = f["Sx"], f["Sy"]
    mag = np.hypot(sx, sy)
    peak = max(float(mag.max()), 1e-14)
    heat(ax, mag, "viridis", 0, peak, "Mean power flow    ·    |⟨S⟩| / Pin   (µm⁻¹)", y)
    ix = slice(2, None, max(1, len(x) // 24))
    iy = slice(2, None, max(1, len(y) // 13))
    weight = np.where(mag > peak * 0.002, 1 / np.maximum(mag, 1e-16), 0)
    ax.quiver(
        x[ix],
        y[iy],
        (weight * sx)[ix, iy].T,
        (weight * sy)[ix, iy].T,
        color="white",
        angles="xy",
        pivot="middle",
        scale=34,
        width=0.004,
        minlength=0,
    )
    # The strips show flux through actual faces, not a thresholded field norm.
    sub = grid[1, 1].subgridspec(2, 1, height_ratios=[1, 3], hspace=0.09)
    strips = fig.add_subplot(sub[0])
    top, bot = f["top"], f["bottom"]
    limit = max(float(np.max(abs(np.array([top, bot])))), 1e-14)
    style(strips, "Side leakage    ·    outward +red   /   inward −blue   (µm⁻¹)")
    strips.imshow(
        [top, bot],
        extent=(a, b, -0.5, 1.5),
        aspect="auto",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        interpolation="nearest",
    )
    strips.set_yticks([1, 0], ["Upper", "Lower"])
    strips.set_xticks([])
    strips.set_xlabel("")
    ax = fig.add_subplot(sub[1])
    style(ax, "")
    ax.set_facecolor(colors["plot"])
    ax.axhline(0, color=colors["sub"], lw=0.6)
    for v, name, color in (
        (top, "Upper", colors["curve"]),
        (bot, "Lower", colors["orange"]),
    ):
        ax.plot(f["edge_x"], v, label=name, color=color, lw=1.5)
    ax.set_xlim(a, b)
    ax.set_ylabel("S out / Pin (µm⁻¹)", color=ink, fontsize=8)
    ax.legend(loc="upper left", frameon=False, labelcolor=ink, fontsize=8)
    fig.canvas.draw()


class Flow(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        self.setWindowTitle("Energy & leakage")
        self.colors = c = parent.colors
        self.setStyleSheet(f"QDialog{{background:{c['base']}}}")
        self.resize(1160, 820)
        root = QVBoxLayout(self)
        header = QHBoxLayout()
        root.addLayout(header)
        d = parent.d
        header.addWidget(
            QLabel(
                f"Energy balance    /    M{d.get('order', 0)} →    ·    {1000 * d['wavelength']:g} nm    ·    {1000 * d['dx']:g} nm mesh    ·    CW FDFD"
            )
        )
        header.addStretch()
        self.export = QPushButton("Export data")
        self.export.clicked.connect(self.save)
        self.export.setEnabled(False)
        header.addWidget(self.export)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        header.addWidget(close)
        self.budget = QLabel("Solving two-port fields…")
        self.budget.setStyleSheet(
            f"background:{c['side']};padding:12px;border-radius:10px;font-size:14px"
        )
        self.budget.setWordWrap(True)
        root.addWidget(self.budget)
        self.figure = Figure(figsize=(10, 5), facecolor=c["base"])
        self.plot = FigureCanvasQTAgg(self.figure)
        root.addWidget(self.plot, 1)
        self.note = QLabel(
            "Requires uniform x leads and confined modes. Uses left incidence at the project wavelength, independent of replay."
        )
        self.note.setWordWrap(True)
        root.addWidget(self.note)
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe(False)
        self.proc = ctx.Process(target=worker, args=(child, d))
        self.proc.start()
        child.close()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(60)

    def poll(self):
        if not self.pipe.poll():
            return
        try:
            result = self.pipe.recv()
        except EOFError:
            result = "Solver stopped before returning a result"
        self.stop()
        if isinstance(result, str):
            self.budget.setText(result)
            return
        self.t, self.f = result
        t = self.t
        self.budget.setText(
            f"Incident  100%     ·     T  {t['T']:.3%}     ·     R  {t['R']:.4%}     ·     Other guided (net)  {t['other_out'] - t['other_in']:.3%}     ·     Absorbed  0%\n"
            f"Side outflow   {t['side']:.4%}    (upper {t['top']:.4%}, lower {t['bottom']:.4%})     ·     End residual  {t['end_residual']:.4%}     ·     Closure / Pin  {t['closure']:.2e}"
        )
        draw(self.figure, self.colors, t, self.f)
        self.note.setText(
            "Dashed lines mark A / B. Arrows show direction. Side flux is measured between A and B just inside the PML. End residual includes nonmodal flux and projection error. Lossless materials."
        )
        self.export.setEnabled(True)

    def save(self):
        folder = QFileDialog.getExistingDirectory(self, "Export energy balance")
        if not folder:
            return
        try:
            import tempfile

            root = Path(tempfile.mkdtemp(prefix="energy-", dir=folder))
            (root / "balance.json").write_text(json.dumps(self.t, indent=2))
            np.savez_compressed(root / "fields.npz", **self.f)
            np.savetxt(
                root / "side.csv",
                np.column_stack([self.f[k] for k in ("edge_x", "top", "bottom")]),
                delimiter=",",
                header="x_um,upper_per_um,lower_per_um",
                comments="",
            )
            self.figure.savefig(root / "energy.png", dpi=160)
            self.note.setText(f"Saved to {root}")
        except OSError as exc:
            self.note.setText(str(exc))

    def stop(self):
        self.timer.stop()
        if self.proc:
            self.pipe.close()
            self.proc.join(0.2)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(1)
            self.proc = None

    def done(self, result):
        self.stop()
        super().done(result)
