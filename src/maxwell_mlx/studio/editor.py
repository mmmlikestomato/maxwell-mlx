"""Transactional parametric layer editor."""

import itertools
from string import Template
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from .cad import BASE, FIELDS, KINDS, MATERIALS, OPS
from .canvas import image
from .model import mesh, validate


class Preview(QLabel):
    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        self.setMouseTracking(True)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(360, 220)
        self.setStyleSheet("background:#081425;border-radius:10px")
        self.mark = None

    def coords(self, event):
        pix = self.pixmap()
        if not pix or pix.isNull():
            return
        d = self.editor.d
        xy = []
        for p, w, size, n in [
            (event.position().x(), self.width(), pix.width(), d["nx"]),
            (
                self.height() - event.position().y(),
                self.height(),
                pix.height(),
                d["ny"],
            ),
        ]:
            v = (p - (w - size) / 2) * n / size - 0.5
            if not -0.5 <= v <= n - 0.5:
                return
            xy.append((round(v) if self.editor.snap.isChecked() else v) * d["dx"])
        return xy

    def mouseMoveEvent(self, event):
        xy = self.coords(event)
        self.mark = event.position() if xy else None
        if xy:
            self.editor.readout.setText(f"{xy[0]:.4f}, {xy[1]:.4f} µm")
        self.update()

    def leaveEvent(self, event):
        self.mark = None
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.editor.vertices:
            pix = self.pixmap()
            if pix and not pix.isNull():
                d = self.editor.d

                def screen(x, y):
                    return QPointF(
                        (self.width() - pix.width()) / 2
                        + (x / d["dx"] + 0.5) * pix.width() / d["nx"],
                        (self.height() + pix.height()) / 2
                        - (y / d["dx"] + 0.5) * pix.height() / d["ny"],
                    )

                pen = QPainter(self)
                pen.setPen(QColor("#ffb54d"))
                points = [screen(*v) for v in self.editor.vertices]
                for point in points:
                    pen.drawEllipse(point, 3, 3)
                for a, b in itertools.pairwise(points):
                    pen.drawLine(a, b)
                pen.end()
        if self.mark:
            p = QPainter(self)
            p.setPen(QColor("#69d7dc"))
            x, y = round(self.mark.x()), round(self.mark.y())
            p.drawLine(x, 0, x, self.height())
            p.drawLine(0, y, self.width(), y)
            p.end()

    def mousePressEvent(self, event):
        xy = self.coords(event)
        if xy:
            if self.editor.trace.isChecked():
                self.editor.vertices.append(xy)
                self.update()
            else:
                self.editor.place(*xy)


class Editor(QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.d = owner.d
        self.vertices = []
        self.setStyleSheet(
            Template("""
        QDialog { background: $base }
        QPlainTextEdit, QTableWidget, QComboBox, QLineEdit, QComboBox QAbstractItemView {
            color:$text; background:$side; alternate-background-color:$bar; gridline-color:$line;
            selection-background-color:$select; selection-color:$text; border:1px solid $line; border-radius:5px }
        QHeaderView::section, QTableCornerButton::section {background:$control; color:$text; padding:4px; border:none}
        QTableWidget::item:selected {background:$select; color:$text}
        """).substitute(owner.colors)
        )
        self.setWindowTitle("Parametric layers   ·   µm")
        self.resize(1160, 730)
        root = QVBoxLayout(self)
        top = QHBoxLayout()
        root.addLayout(top, 3)
        side = QVBoxLayout()
        top.addLayout(side)
        side.addWidget(QLabel("Parameters    ·    nm / µm / mm"))
        self.params = QPlainTextEdit()
        self.params.setMaximumWidth(255)
        cad = self.d.get("cad", {"params": "width = 500nm\npitch = 1um", "rows": []})
        self.params.setPlainText(cad["params"])
        side.addWidget(self.params)
        side.addWidget(
            QLabel(
                "Index presets    ·    constant n\n"
                + "\n".join(f"{k}    {v:g}" for k, v in MATERIALS.items())
            )
        )
        self.snap = QCheckBox("Snap to mesh")
        self.snap.setChecked(True)
        side.addWidget(self.snap)
        self.trace = QCheckBox("Trace polygon · uncheck to finish")
        self.trace.toggled.connect(self.trace_polygon)
        side.addWidget(self.trace)
        self.readout = QLabel("Click to place selection")
        side.addWidget(self.readout)
        self.preview = Preview(self)
        top.addWidget(self.preview, 1)
        bar = QHBoxLayout()
        root.addLayout(bar)

        def action(layout, name, fn):
            b = QPushButton(name)
            b.setAutoDefault(False)
            b.clicked.connect(lambda: fn())
            layout.addWidget(b)
            return b

        for kind in KINDS:
            action(bar, "+ " + kind, lambda k=kind: self.add(k))
        bar.addStretch()
        for op in ("Group", "Ungroup", "Copy", "Mirror X", "Lock", "Unlock", "Delete"):
            action(bar, op, lambda k=op: self.transform(k))
        self.table = t = QTableWidget(0, len(FIELDS))
        t.setHorizontalHeaderLabels(FIELDS)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.ExtendedSelection)
        t.setAlternatingRowColors(True)
        for j, key in enumerate(FIELDS):
            t.setColumnWidth(
                j,
                {
                    "Kind": 118,
                    "Operation": 120,
                    "Points": 220,
                    "Show": 62,
                    "Lock": 58,
                }.get(key, 84),
            )
        root.addWidget(t, 2)
        root.addWidget(
            QLabel(
                "Arc: Width = center diameter, Height = thickness, Points = sweep °    ·    Polygon: local x,y; x,y; …    ·    Show: 1 / 0    ·    Amber = design region"
            )
        )
        bottom = QHBoxLayout()
        root.addLayout(bottom)
        self.note = QLabel()
        self.note.setWordWrap(True)
        bottom.addWidget(self.note, 1)
        action(bottom, "Cancel", self.reject)
        self.apply = action(bottom, "Apply", self.accept)
        self.apply.setObjectName("go")
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.render)
        self.params.textChanged.connect(self.schedule)
        t.itemChanged.connect(self.schedule)
        self.populate(cad["rows"])
        self.schedule()

    def trace_polygon(self, enabled):
        if not enabled:
            if len(self.vertices) >= 3:
                rows = self.rows()
                x, y = self.vertices[0]
                points = ";".join(f"{u - x:.9g},{v - y:.9g}" for u, v in self.vertices)
                self.populate(
                    rows
                    + [
                        BASE
                        | {
                            "Kind": "Polygon",
                            "X": f"{x:.9g}",
                            "Y": f"{y:.9g}",
                            "Points": points,
                        }
                    ],
                    [len(rows)],
                )
            self.vertices.clear()
            self.preview.update()

    def schedule(self, *args):
        self.timer.start(140)

    def rows(self):
        t = self.table
        return [
            {
                key: (
                    t.cellWidget(i, j).currentText()
                    if t.cellWidget(i, j)
                    else t.item(i, j).text().strip()
                )
                for j, key in enumerate(FIELDS)
            }
            for i in range(t.rowCount())
        ]

    def populate(self, rows, selected=()):
        t = self.table
        t.setRowCount(0)
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            locked = r["Lock"] == "1"
            for j, key in enumerate(FIELDS):
                if key in ("Kind", "Operation"):
                    w = QComboBox()
                    w.addItems(KINDS if key == "Kind" else OPS)
                    w.setCurrentText(r[key])
                    w.setEnabled(not locked)
                    w.currentTextChanged.connect(self.schedule)
                    t.setCellWidget(i, j, w)
                else:
                    item = QTableWidgetItem(r[key])
                    if locked or key == "Lock":
                        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    t.setItem(i, j, item)
        for i in selected:
            for j in range(len(FIELDS)):
                if t.item(i, j):
                    t.item(i, j).setSelected(True)
        self.schedule()

    def add(self, k):
        rows = self.rows()
        r = BASE | {
            "Kind": k,
            "X": str(round((self.d["nx"] - 1) * self.d["dx"] / 2, 8)),
            "Y": str(round((self.d["ny"] - 1) * self.d["dx"] / 2, 8)),
        }
        if k == "Polygon":
            r["Points"] = "-1,-0.5;1,-0.5;0,0.5"
        if k == "Arc":
            r["Points"] = "90"
        self.populate(rows + [r], [len(rows)])
        self.table.scrollToBottom()

    def selected(self, rows):
        ids = {idx.row() for idx in self.table.selectedIndexes()}
        groups = {rows[i]["Group"] for i in ids} - {""}
        return sorted(ids | {i for i, r in enumerate(rows) if r["Group"] in groups})

    def transform(self, op):
        rows = self.rows()
        ids = self.selected(rows)
        if not ids:
            return
        if op != "Unlock" and any(rows[i]["Lock"] == "1" for i in ids):
            self.note.setText("Unlock the selection first")
            return
        group = uuid4().hex[:8]
        for i in ids:
            r = rows[i]
            if op in ("Group", "Ungroup"):
                r["Group"] = group if op == "Group" else ""
            elif op in ("Lock", "Unlock"):
                r["Lock"] = "1" if op == "Lock" else "0"
            elif op == "Copy":
                rows.append(
                    r
                    | {
                        "Group": group if r["Group"] else "",
                        "X": f"({r['X']})+{self.d['dx']}",
                    }
                )
            elif op == "Mirror X":
                r["X"] = f"{(self.d['nx'] - 1) * self.d['dx']}-({r['X']})"
                r["Step X"] = f"-({r['Step X']})"
                r["Angle"] = f"180-({r['Angle']})"
                if r["Kind"] == "Arc":
                    r["Points"] = f"-({r['Points']})"
                elif r["Kind"] == "Polygon":
                    try:
                        r["Points"] = ";".join(
                            f"{x},-({y})"
                            for x, y in (p.split(",") for p in r["Points"].split(";"))
                        )
                    except ValueError:
                        self.note.setText("Fix polygon vertices first")
                        return
        if op == "Delete":
            rows = [r for i, r in enumerate(rows) if i not in ids]
            ids = []
        if op == "Copy":
            ids = range(len(rows) - len(ids), len(rows))
        self.populate(rows, ids)

    def place(self, x, y):
        rows = self.rows()
        ids = self.selected(rows)
        if not ids or any(rows[i]["Lock"] == "1" for i in ids):
            return
        for key, val in zip(("X", "Y"), (x, y)):
            origin = rows[ids[0]][key]
            for i in ids[1:]:
                rows[i][key] = f"({rows[i][key]})-({origin})+{val:.9g}"
            rows[ids[0]][key] = f"{val:.9g}"
        self.populate(rows, ids)

    def render(self):
        cad = {"params": self.params.toPlainText(), "rows": self.rows()}
        d = self.d | {"version": 2, "cad": cad}
        try:
            validate(d)
            e, region = mesh(d)
            pix = QPixmap.fromImage(image(1 - e, max(float(e.max() - 1), 0.01)))
            if region.any():
                img = pix.toImage()
                data = np.frombuffer(img.bits(), np.uint8).reshape(
                    img.height(), img.width(), 4
                )
                data[region.T[::-1]] = [75, 180, 255, 255]
                pix = QPixmap.fromImage(img)
            self.preview.setPixmap(
                pix.scaled(
                    self.preview.size(), Qt.KeepAspectRatio, Qt.FastTransformation
                )
            )
            self.note.setText(
                f"{d['nx']} × {d['ny']}   ·   {d['dx'] * 1000:g} nm   ·   {np.count_nonzero(e != 1)} material nodes   ·   {region.sum()} design nodes"
            )
            self.result_doc = d
            return True
        except ValueError as exc:
            self.preview.clear()
            self.note.setText(str(exc))
            return False

    def accept(self):
        self.trace.setChecked(False)
        if self.render():
            super().accept()
