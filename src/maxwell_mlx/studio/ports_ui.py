"""Modal analysis in an isolated CPU process, linked to the Metal document."""

import csv
import multiprocessing as mp

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .diagnostics import sites
from .model import material, validate
from .panel import Plot
from .photonics import auto_grid, mode, resample, run_scan


class Ports(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.d = d = parent.d
        self.colors = c = parent.colors
        self.setWindowTitle("Photonics   ·   TMz   /   Two-port analysis")
        self.setStyleSheet(f"""
        QDialog {{ background:{c["base"]} }}
        QLineEdit,QComboBox,QTableWidget,QComboBox QAbstractItemView {{background:{c["side"]}; color:{c["text"]};border:1px solid {c["line"]}; padding:4px;gridline-color:{c["line"]};selection-background-color:{c["select"]}}}
        QHeaderView::section,QTableCornerButton::section {{background:{c["control"]};color:{c["text"]};padding:4px;border:none}}
        """)
        self.resize(1150, 760)
        root = QVBoxLayout(self)
        header = QHBoxLayout()
        root.addLayout(header)
        header.addWidget(
            QLabel(
                "Photonics     /     Guided modes     ·     2 × 2 complex S     ·     CPU FDFD"
            )
        )
        header.addStretch()
        self.status = QLabel("Ready")
        header.addWidget(self.status)
        body = QHBoxLayout()
        root.addLayout(body, 1)
        self.settings = QWidget()
        self.settings.setFixedWidth(280)
        body.addWidget(self.settings)
        form = QFormLayout(self.settings)
        form.setVerticalSpacing(9)

        def entry(label, value):
            w = QLineEdit(str(value))
            form.addRow(label, w)
            w.textChanged.connect(self.invalidate)
            return w

        def button(layout, name, fn):
            w = QPushButton(name)
            w.setAutoDefault(False)
            w.clicked.connect(fn)
            if isinstance(layout, QFormLayout):
                layout.addRow(w)
            else:
                layout.addWidget(w)
            return w

        self.order = QSpinBox()
        self.order.setRange(0, 15)
        self.order.setValue(d.get("order", 0))
        form.addRow("Mode M", self.order)
        self.order.valueChanged.connect(self.invalidate)
        self.pitch = entry("Pitch · nm", round(d["dx"] * 1000, 6))
        self.ppw = entry("Nodes / λ min", 20)
        button(form, "Auto pitch", self.automatic)
        x, y, a, b = sites(d)
        self.locations = [
            entry(label, round(v * d["dx"], 8))
            for label, v in zip(
                (
                    "Source X · µm",
                    "Probe X · µm",
                    "Probe Y · µm",
                    "Port A · µm",
                    "Port B · µm",
                ),
                (d["sx"], x, y, a, b),
            )
        ]
        button(form, "Solve modes", self.solve)
        self.start = entry("Start · µm", round(d["wavelength"] - 0.05, 5))
        self.end = entry("Stop · µm", round(d["wavelength"] + 0.05, 5))
        self.count = QSpinBox()
        self.count.setRange(1, 31)
        self.count.setValue(5)
        self.count.valueChanged.connect(self.invalidate)
        form.addRow("Samples", self.count)
        self.key = QComboBox()
        self.key.addItems(["Scan only"])
        if "cad" in d:
            if [r["Kind"] for r in d["cad"]["rows"]] == [
                "Box",
                "Box",
                "Arc",
                "Arc",
                "Box",
            ]:
                self.key.addItem("S bend °")
            self.key.addItems(
                [
                    s.split("=")[0].strip()
                    for s in d["cad"]["params"].replace(";", "\n").splitlines()
                    if "=" in s
                ]
            )
        self.key.currentTextChanged.connect(self.invalidate)
        form.addRow("Optimize", self.key)
        self.values = entry(
            "Candidates", "75,60,50,45" if self.key.findText("S bend °") >= 0 else ""
        )
        self.runbutton = button(form, "Run sweep", self.run)
        self.runbutton.setObjectName("go")
        charts = QVBoxLayout()
        body.addLayout(charts, 1)
        self.profiles, self.power, self.loss = [Plot(self) for _ in range(3)]
        for p in (self.profiles, self.power, self.loss):
            charts.addWidget(p, 1)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["λ · µm", "S11", "S12", "S21", "S22", "T %", "IL dB"]
        )
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setMinimumHeight(155)
        charts.addWidget(self.table)
        self.note = QLabel()
        self.note.setWordWrap(True)
        root.addWidget(self.note)
        actions = QHBoxLayout()
        root.addLayout(actions)
        self.export = button(actions, "Export CSV", self.save)
        actions.addStretch()
        button(actions, "Close", self.reject)
        self.use = button(actions, "Apply mode && grid", self.apply)
        self.take = button(actions, "Apply best", self.apply_best)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.proc = None
        self.invalidate()
        self.solve()

    def invalidate(self, *args):
        self.rows = []
        self.export.setEnabled(False)
        self.take.setEnabled(False)
        self.table.setRowCount(0)
        for plot in (self.profiles, self.loss, self.power):
            plot.data = None
            plot.update()
        self.status.setText("Settings changed")
        self.note.setText(
            "Coordinates snap to nearest node. Mode preview uses the project wavelength. Sweep uses two independent launches."
        )

    def automatic(self):
        try:
            q = auto_grid(self.d, float(self.ppw.text()))
            self.pitch.setText(str(round(q["dx"] * 1000, 6)))
            self.solve()
        except (ValueError, OverflowError) as e:
            self.note.setText(str(e))

    def document(self):
        dx = float(self.pitch.text()) / 1000
        q = resample(self.d, dx)
        sx, *monitors = [round(float(v.text()) / dx) for v in self.locations]
        q.update(sx=sx, monitors=monitors, order=self.order.value(), guided=True)
        validate(q)
        return q

    def solve(self):
        try:
            d = self.document()
            e = material(d)
            _, _, a, b = sites(d)
            wl = d["wavelength"]
            m = d["order"]
            mode(e, d, d["sx"], wl, m)
            n, u = mode(e, d, a, wl, m)
            k, v = mode(e, d, b, wl, m)
            self.profiles.data = (
                f"M{m}    ·    Ez(y / µm)    ·    λ {wl:g} µm    ·    n eff   {n:.6f}  /  {k:.6f}",
                "profile",
                np.arange(d["ny"]) * d["dx"],
                [u, v],
            )
            self.profiles.update()
            self.status.setText(f"{d['nx']} × {d['ny']}   ·   M{m}")
            self.note.setText(
                "L² normalized mode profiles at A and B. Apply mode && grid enables the +x Metal launch."
            )
            return d
        except (ValueError, OverflowError) as exc:
            self.note.setText(str(exc))
            return None

    def run(self):
        self.invalidate()
        d = self.solve()
        if d is None:
            return
        try:
            waves = np.linspace(
                float(self.start.text()), float(self.end.text()), self.count.value()
            )
            if not np.all((waves >= 0.01) & (waves <= 100)) or (
                len(waves) > 1 and waves[0] >= waves[-1]
            ):
                raise ValueError("Check wavelength range")
            key = self.key.currentText()
            values = (
                []
                if not self.key.currentIndex()
                else [float(v) for v in self.values.text().split(",")]
            )
            if len(values) > 16 or not np.isfinite(values).all():
                raise ValueError("Up to 16 finite candidates")
        except ValueError as exc:
            self.note.setText(str(exc))
            return
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe(False)
        self.proc = ctx.Process(
            target=run_scan, args=(child, d, waves, d["order"], key, values)
        )
        self.proc.start()
        child.close()
        self.settings.setEnabled(False)
        self.use.setEnabled(False)
        self.status.setText("Solving straight reference…")
        self.timer.start(50)

    def poll(self):
        if not self.pipe.poll():
            return
        try:
            msg = self.pipe.recv()
        except EOFError:
            msg = ("error", "Solver exited without results")
        if msg[0] == "progress":
            self.status.setText(f"FDFD    {msg[1]} / {msg[2]}")
            return
        self.stop()
        if msg[0] == "error":
            self.note.setText(msg[1])
            self.status.setText("Check setup")
            return
        self.rows, (label, self.best) = msg[1]
        old = [r for r in self.rows if r["case"] == "Original"]
        best = [r for r in self.rows if r["case"] == label]
        waves = np.array([r["um"] for r in old])
        for plot, key, title in [
            (self.power, "T", "Modal transmission   |S21|²   /   λ (µm)"),
            (self.loss, "excess_dB", "Excess loss   ·   dB vs straight   /   λ (µm)"),
        ]:
            series = [
                [r[key] for r in rows]
                for rows in ([old, best] if label != "Original" else [old])
            ]
            plot.data = (title, "compare", waves, series)
            plot.update()
        self.table.setRowCount(len(best))
        for i, r in enumerate(best):
            vals = (
                [f"{r['um']:.5g}"]
                + [
                    f"{r[k + '_re']:.4f}{r[k + '_im']:+.4f}i"
                    for k in ("S11", "S12", "S21", "S22")
                ]
                + [f"{100 * r['T']:.3f}", f"{r['IL_dB']:.3f}"]
            )
            for j, text in enumerate(vals):
                self.table.setItem(i, j, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        self.status.setText(f"Selected    ·    {label}")
        self.note.setText(
            f"Selected matrix    ·    minimum |S21|²   {min(r['T'] for r in old):.2%} → {min(r['T'] for r in best):.2%}     ·     max |S12 − S21|   {max(r['reciprocity'] for r in self.rows):.2e}    ·    Other modes and radiation excluded."
        )
        self.take.setEnabled(True)
        self.export.setEnabled(True)

    def stop(self):
        self.timer.stop()
        if self.proc:
            self.pipe.close()
            self.proc.join(0.15)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(1)
            self.proc = None
        self.settings.setEnabled(True)
        self.use.setEnabled(True)

    def done(self, result):
        self.stop()
        super().done(result)

    def apply(self):
        self.output = self.solve()
        if self.output is not None:
            self.accept()

    def apply_best(self):
        self.output = self.best
        self.accept()

    def save(self):
        path = QFileDialog.getSaveFileName(self, "Export", "ports.csv", "CSV (*.csv)")[
            0
        ]
        if path:
            try:
                with open(path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=self.rows[0])
                    writer.writeheader()
                    writer.writerows(self.rows)
            except OSError as exc:
                self.note.setText(str(exc))
