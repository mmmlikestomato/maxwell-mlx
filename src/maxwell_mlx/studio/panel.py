"""Live charts and portable, numerical analysis exports."""

import json
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .diagnostics import fft, reason, sites


class Plot(QWidget):
    def __init__(self, owner):
        self.owner = owner
        super().__init__()
        self.setMinimumHeight(147)
        self.data = None

    def paintEvent(self, event):
        p = QPainter(self)
        palette = self.owner.colors
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(palette["plot"]))
        p.drawRoundedRect(self.rect(), 12, 12)
        p.setBrush(Qt.NoBrush)
        p.setPen(QColor(palette["text"]))
        if self.data is None:
            p.drawText(self.rect(), Qt.AlignCenter, "Run to collect samples")
            p.end()
            return
        title, _unit, x, series = self.data
        p.drawText(10, 18, title)
        if len(series) == 2 and self.width() > 300:
            keys = {"lambda_um": ("R", "T"), "compare": ("Old", "New")}.get(
                _unit, ("A", "B")
            )
            for i, key in enumerate(keys):
                x0 = self.width() - 104 + i * 49
                p.setPen(QColor(palette["curve" if not i else "orange"]))
                p.drawText(x0, 18, "● " + key)
        width = self.width() - 88
        height = self.height() - 61
        lo = min(0, min(float(min(y)) for y in series))
        hi = max(0, max(float(max(y)) for y in series))
        if hi == lo:
            hi = lo + 1
        left, right = x[0], x[-1]
        if right == left:
            right = left + 0.01
        for frac in [0, 0.5, 1]:
            y = round(31 + height * frac)
            p.setPen(QColor(palette["line"]))
            p.drawLine(65, y, 65 + width, y)
            p.setPen(QColor(palette["sub"]))
            p.drawText(4, y + 4, f"{hi - (hi - lo) * frac:.2g}")
            p.drawText(
                round(55 + width * frac),
                self.height() - 10,
                f"{left + frac * (right - left):.3g}",
            )
        p.setRenderHint(QPainter.Antialiasing)
        for values, color in zip(
            series, (palette["curve"], palette["orange"]), strict=False
        ):
            p.setPen(QPen(QColor(color), 1.6))
            points = QPolygonF(
                [
                    QPointF(
                        65 + width * (a - left) / (right - left),
                        31 + height * (hi - b) / (hi - lo),
                    )
                    for a, b in zip(x, values, strict=True)
                ]
            )
            p.drawPolyline(points)
            if len(x) < 20:
                for point in points:
                    p.drawEllipse(point, 2.4, 2.4)
        p.end()


def datasets(d, dt, rows, results, display=False):
    a = np.asarray(rows)
    n = len(rows)
    if n < 3:
        return []
    x, y, _, _ = sites(d)
    f, amp = fft(a[:, 0], dt)
    top = int(amp.argmax())
    if display:
        end = max(
            8, np.searchsorted(f, max(3 * 299.792458 / d["wavelength"], 1.3 * f[top]))
        )
        f, amp = f[:end], amp[:end]
    index = np.arange(n)
    if display:
        index = index[-1500:]
    out = [
        (
            f"P  ({x}, {y})   ·   Ez (a.u.)   /   fs",
            "time_fs",
            (index + 1) * dt,
            [a[index, 0]],
        ),
        (f"Hann FFT   ·   peak {f[top]:.1f} THz   /   |Ez|", "frequency_THz", f, [amp]),
        (
            "Flux +x   ·   A / B (a.u.)   /   fs",
            "time_fs",
            (index + 0.5) * dt,
            [a[index, 1], a[index, 2]],
        ),
    ]
    if results:
        r = np.array(results)
        out.append(
            (
                "R / T(air)   ·   wavelength (µm)",
                "lambda_um",
                r[:, 0],
                [r[:, -2], r[:, -1]],
            )
        )
    return out


class Panel(QWidget):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        layout.addLayout(bar)
        self.toggle = QPushButton("Power / sweep")
        self.toggle.setCheckable(True)
        self.toggle.toggled.connect(self.redraw)
        bar.addWidget(self.toggle)
        self.info = QLabel()
        self.info.setObjectName("detail")
        bar.addWidget(self.info, 1)
        self.export = QPushButton("Export data")
        self.export.clicked.connect(self.save)
        bar.addWidget(self.export)
        self.expanded = False
        self.plots = plots = QHBoxLayout()
        layout.addLayout(plots)
        self.charts = [Plot(owner) for _ in range(4)]
        for c in self.charts:
            plots.addWidget(c)
        for c in self.charts[2:]:
            c.hide()
        self.setFixedHeight(190)

    def expand(self, enabled):
        self.expanded = enabled
        self.toggle.setVisible(not enabled)
        self.plots.setDirection(
            QHBoxLayout.Direction.TopToBottom
            if enabled
            else QHBoxLayout.Direction.LeftToRight
        )
        for c in self.charts[2:]:
            c.setVisible(enabled)
        self.setMinimumSize(388 if enabled else 0, 0 if enabled else 190)
        self.setMaximumSize(438 if enabled else 16777215, 16777215 if enabled else 190)
        self.layout().setContentsMargins(
            0, 12 if enabled else 0, 12 if enabled else 0, 12 if enabled else 0
        )
        self.redraw()

    def redraw(self):
        w = self.owner
        data = datasets(w.d, w.dt, w.rows, w.results, True)
        power = self.toggle.isChecked()
        self.toggle.setText("Probe / FFT" if power else "Power / sweep")
        self.export.setEnabled(bool(data) and not w.busy)
        if w.results:
            wl, inc, back, out, empty_out, raw, r, t = w.results[-1]
            w.indicator.setText(f"Ports    ·    {wl:.3f} µm")
            for label, v in zip(w.metrics, (r, t), strict=True):
                label.setText(f"{v:.2%}")
            text = f"{len(w.results)} runs    ·    Last {wl:.3f} µm"
            self.info.setToolTip(
                f"Incident {inc:.5g}   reflected {back:.5g}   transmitted {out:.5g}   B air {empty_out:.5g} a.u.   B/A {raw:.2%}"
            )
        else:
            w.indicator.setText("Port analysis")
            for label in w.metrics:
                label.setText("—")
            text = reason(w.d) or f"{len(w.rows)} samples    ·    CW / air reference"
            self.info.setToolTip("")
        self.info.setText(text)
        for j, c in enumerate(
            self.charts, start=2 if power and not self.expanded else 0
        ):
            c.data = data[j] if j < len(data) else None
            c.update()

    def save(self):
        directory = QFileDialog.getExistingDirectory(self, "Choose parent folder")
        if directory:
            from tempfile import mkdtemp

            try:
                root = Path(mkdtemp(prefix="maxwell-", dir=directory))
                self.write(root)
                QMessageBox.information(self, "Export", str(root))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Export", str(exc))

    def write(self, root):
        from matplotlib.figure import Figure

        w = self.owner
        data = datasets(w.d, w.dt, w.rows, w.results)
        fig = Figure(figsize=(11, 6.6), layout="constrained")
        axes = fig.subplots(2, 2).ravel()
        fig.suptitle(
            f"TMz   /   {w.d['nx']} × {w.d['ny']}   /   probe λ₀ = {w.d['wavelength']} µm   /   {len(w.rows)} samples"
        )
        labels = [["Ez"], ["amplitude"], ["A", "B"], ["R (A ref)", "T (B ref)"]]
        for i, (title, unit, x, ys) in enumerate(data):
            ax = axes[i]
            ax.set_title(title, loc="left", size=11)
            for y, label, color in zip(
                ys, labels[i], ["#007c85", "#d36b1b"], strict=False
            ):
                ax.plot(
                    x,
                    y,
                    label=label,
                    color=color,
                    marker="o" if i == 3 else None,
                    lw=1.3,
                )
            if i == 1:
                ax.set_xlim(
                    0,
                    min(
                        x[-1],
                        max(
                            3 * 299.792458 / w.d["wavelength"],
                            x[np.argmax(ys[0])] * 1.3,
                        ),
                    ),
                )
            ax.set_xlabel(unit.replace("_", " "))
            ax.grid(alpha=0.22)
            if i >= 2:
                ax.legend()
            if i < 3:
                np.savetxt(
                    root / ["probe.csv", "fft.csv", "flux.csv"][i],
                    np.column_stack([x, *ys]),
                    delimiter=",",
                    comments="",
                    header=",".join([unit, *labels[i]]),
                )
        if w.results:
            np.savetxt(
                root / "ports.csv",
                w.results,
                delimiter=",",
                comments="",
                header="lambda_um,P_inc,P_back,P_out,P_air_B,T_over_A,R,T_over_air_B",
            )
        else:
            axes[-1].set_visible(False)
        (root / "project.mxsim").write_text(json.dumps(w.d, indent=2))
        for ext in ["pdf", "png"]:
            fig.savefig(root / ("analysis." + ext), dpi=220)
