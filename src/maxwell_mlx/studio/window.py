import json
import multiprocessing as mp
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .canvas import Canvas, image, material_overlay
from .diagnostics import reason, sites
from .model import (
    TEMPLATES,
    limits,
    mesh,
    project,
    shape_limits,
    template,
    validate,
    worker,
)
from .panel import Panel
from .recovery import Draft, atomic_save
from .theme import CSS, DARK, LIGHT, icon, settings, strip, symbol


def heading(layout, text):
    lab = QLabel(text)
    lab.setObjectName("heading")
    layout.addWidget(lab)
    return lab


def title(layout, text):
    lab = QLabel(text)
    lab.setProperty("title", True)
    layout.addWidget(lab)
    return lab


def row(parent):
    r = QHBoxLayout()
    parent.addLayout(r)
    return r


def button(layout, text, fn):
    b = QPushButton(text)
    b.clicked.connect(lambda: fn())
    layout.addWidget(b)
    return b


class Studio(QWidget):
    def __init__(self, *, protect=True):
        super().__init__()
        self.setWindowTitle("Maxwell Studio   /   2D electromagnetics")
        self.resize(1380, 930)
        self.setObjectName("studio")
        self.prefs = settings()
        self.colors = DARK
        self.d = project()
        self.protect = protect
        self.saved = deepcopy(self.d)
        self.draft = Draft(Path(self.prefs.fileName()).parent / "Recovery")
        self.draft_error = False
        self.undo_stack = []
        self.redo_stack = []
        self.busy = self.paused = self.playing = False
        self.proc = None
        self.samples = []
        self.rows = []
        self.results = []
        self.tool = "Select"
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        main = QVBoxLayout(self)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)
        top = strip(main, "top")
        brand = QLabel("Maxwell Studio")
        top.addWidget(brand)
        brand.setObjectName("brand")
        top.addSpacing(15)
        for t, fn, key in [
            ("New", self.new, "Ctrl+N"),
            ("Open", self.load, "Ctrl+O"),
            ("Save", self.save, "Ctrl+S"),
            ("Undo", self.undo, "Ctrl+Z"),
            ("Redo", self.redo, "Ctrl+Shift+Z"),
        ]:
            symbol(button(top, "", fn), t)
            QShortcut(key, self, activated=fn)
        top.addStretch()
        modes = strip(top, "segment")
        self.views = QButtonGroup(self)
        for t in ("Design", "Simulate", "Analyze"):
            b = button(modes, t, lambda t=t: self.workspace(t))
            b.setCheckable(True)
            self.views.addButton(b)
            b.setChecked(t == "Simulate")
        top.addStretch()
        self.theme = button(top, "", self.toggle_theme)
        self.theme.setMinimumWidth(84)
        top.addSpacing(10)
        self.status = QLabel("Ready")
        self.status.setObjectName("status")
        top.addWidget(self.status)
        top.addSpacing(8)
        self.runbutton = button(top, "▶  Run Metal", self.start)
        self.runbutton.setObjectName("go")
        self.pausebutton = button(top, "Pause", self.pause)
        self.stopbutton = button(top, "Stop", self.stop)
        self.body = body = row(main)
        body.setSpacing(0)
        self.left = QWidget()
        self.left.setFixedWidth(220)
        self.left.setObjectName("side")
        body.addWidget(self.left)
        left = QVBoxLayout(self.left)
        left.setContentsMargins(16, 16, 16, 18)
        left.setSpacing(9)
        heading(left, "Project")
        self.templates = QPushButton("Templates")
        menu = QMenu(self.templates)
        for key, label in TEMPLATES.items():
            menu.addAction(label).triggered.connect(
                lambda checked=False, k=key: self.create_template(k)
            )
        self.templates.setMenu(menu)
        left.addWidget(self.templates)
        self.cad_button = button(left, "Parametric layers", self.edit_layers)
        title(left, "Grid objects   ·   cells")
        self.tree = QListWidget()
        self.tree.setMinimumHeight(86)
        self.tree.currentRowChanged.connect(self.selection)
        left.addWidget(self.tree)
        act = row(left)
        button(act, "Copy", lambda: self.duplicate(1))
        button(act, "Array ×3", lambda: self.duplicate(2))
        button(left, "Delete selected", self.remove)
        title(left, "Material    ·    cells")
        self.attrs = self.form(
            left,
            shape_limits,
            ["Center X", "Center Y", "Width", "Height", "Index n"],
            True,
        )
        title(left, "Display range    ·    ± Ez")
        self.scale = QDoubleSpinBox()
        self.scale.setDecimals(6)
        self.scale.setRange(0.000001, 100)
        self.scale.setSingleStep(0.0001)
        self.scale.setValue(0.00065)

        left.addWidget(self.scale)
        ramp = QLabel()
        ramp.setFixedHeight(7)
        ramp.setStyleSheet(
            "background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #b3f8ff,stop:0.25 #009ddd,stop:0.5 #081425,stop:0.75 #f76e34,stop:1 #ffee9c)"
        )
        left.addWidget(ramp)
        left.addWidget(QLabel("− max                 0             + max"))
        left.addSpacing(8)
        self.indicator = title(left, "Port analysis")
        indicators = row(left)
        self.metrics = []
        for key, label in [("metric", "Reflection"), ("transmission", "T / air")]:
            column = QVBoxLayout()
            indicators.addLayout(column)
            metric = QLabel("—")
            metric.setObjectName(key)
            column.addWidget(metric)
            self.metrics.append(metric)
            column.addWidget(QLabel(label))
        self.mid = mid = QVBoxLayout()
        mid.setContentsMargins(14, 11, 14, 10)
        mid.setSpacing(7)
        body.addLayout(mid, 1)
        rack = row(mid)
        rack.addStretch()
        tools = strip(rack, "float")
        rack.addStretch()
        self.group = QButtonGroup(self)
        for t in ["Select", "Box", "Disk", "Source", "Pan", "Probe", "A", "B"]:
            b = button(tools, t, lambda t=t: setattr(self, "tool", t))
            if t not in ("A", "B"):
                symbol(b, t)
                if t != "Probe":
                    b.setText("")
            else:
                b.setToolTip("Input section" if t == "A" else "Output section")
            b.setCheckable(True)
            self.group.addButton(b)
            b.setChecked(t == "Select")
        self.canvas = Canvas(self)
        self.scale.valueChanged.connect(self.canvas.update)
        tools.addSpacing(10)
        self.grid = QCheckBox("Grid")
        self.grid.toggled.connect(self.canvas.update)
        tools.addWidget(self.grid)
        symbol(button(tools, "", self.canvas.home), "Fit")
        mid.addWidget(self.canvas, 1)
        controls = row(mid)
        controls.setContentsMargins(20, 1, 20, 1)
        playback = strip(controls, "float")
        self.playbutton = button(playback, "▶ Replay", self.play)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.show_frame)
        playback.addWidget(self.slider, 1)
        playback.addSpacing(12)
        self.time = QLabel("Step 0")
        playback.addWidget(self.time)
        self.gif = button(playback, "Export GIF", self.export)
        bottom = row(mid)
        self.meta = QLabel()
        self.meta.setObjectName("detail")
        bottom.addWidget(self.meta)
        bottom.addStretch()
        self.cursor = QLabel()
        self.cursor.setMinimumWidth(226)
        self.cursor.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        bottom.addWidget(self.cursor)
        scroll = QScrollArea()
        scroll.setFixedWidth(249)
        self.inspector = scroll
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        body.addWidget(scroll)
        self.right = QWidget()
        self.right.setObjectName("side")
        scroll.setWidget(self.right)
        right = QVBoxLayout(self.right)
        right.setContentsMargins(16, 16, 16, 18)
        right.setSpacing(5)
        heading(right, "Inspector")
        title(right, "Grid    ·    FDTD")
        self.inputs = self.form(
            right,
            dict(list(limits.items())[:7]),
            [
                "Nodes X",
                "Nodes Y",
                "Pitch µm",
                "Courant",
                "PML cells",
                "Steps",
                "Frame stride",
            ],
        )
        title(right, "Source")
        self.inputs.update(
            self.form(
                right, dict(list(limits.items())[7:-1]), ["X cell", "Y cell", "λ₀ µm"]
            )
        )
        self.pulse = QCheckBox("Gaussian pulse (off = CW)")
        self.pulse.clicked.connect(lambda v: self.change(pulse=int(v)))
        right.addWidget(self.pulse)
        self.guided = QCheckBox("Slab mode   +x")
        self.guided.setToolTip(
            "Launch the selected mode of the index profile at X. Y is automatic."
        )
        self.guided.clicked.connect(lambda v: self.change(guided=v))
        right.addWidget(self.guided)
        button(right, "Modes && S parameters", self.open_ports)
        button(right, "Energy && leakage", self.open_flow)
        title(right, "Preflight")
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setObjectName("detail")
        right.addWidget(self.info)
        title(right, "Monitors")
        self.sites = QLabel()
        right.addWidget(self.sites)
        button(right, "Reset monitors", lambda: self.change(monitors=None))
        title(right, "Sweep    ·    µm")
        self.sweep = self.form(
            right,
            {"start": (0.01, 100.0), "end": (0.01, 100.0), "count": (2, 31)},
            ["From", "To", "Points"],
        )
        self.scan = button(right, "Run λ sweep", lambda: self.start(True))
        right.addStretch()
        self.panel = Panel(self)
        mid.addWidget(self.panel)

        self.apply_theme(self.prefs.value("mode", "dark") != "light")
        self.refresh()

    def workspace(self, mode):
        expanded = mode == "Analyze"
        self.inspector.setVisible(not expanded)
        if expanded != self.panel.expanded:
            old, new = (self.mid, self.body) if expanded else (self.body, self.mid)
            old.removeWidget(self.panel)
            self.panel.expand(expanded)
            new.addWidget(self.panel)
        self.panel.setVisible(mode != "Design")

    def toggle_theme(self):
        self.apply_theme(self.colors is LIGHT)
        self.prefs.setValue("mode", "dark" if self.colors is DARK else "light")
        self.prefs.sync()
        if self.prefs.status() != self.prefs.Status.NoError:
            self.theme.setToolTip("Theme changed for this session only")

    def apply_theme(self, dark):
        self.colors = DARK if dark else LIGHT
        target = "Light" if dark else "Dark"
        self.theme.setText(target)
        symbol(self.theme, target)
        self.theme.setToolTip(f"Switch to {target.lower()} appearance")
        self.setStyleSheet(CSS.substitute(self.colors))
        for b in self.findChildren(QPushButton):
            if key := b.property("symbol"):
                b.setIcon(icon(key, self.colors["text"]))
        self.update_symbols()
        self.canvas.update()
        for chart in self.panel.charts:
            chart.update()

    def update_symbols(self):
        for i, obj in enumerate(self.d["objects"]):
            if item := self.tree.item(i):
                item.setIcon(icon(obj["kind"], self.colors["blue"]))

    def form(self, layout, ranges, labels, obj=False):
        form = QFormLayout()
        layout.addLayout(form)
        form.setVerticalSpacing(4)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        boxes = {}
        for (k, (lo, hi)), label in zip(ranges.items(), labels, strict=True):
            b = QSpinBox() if type(lo) is int else QDoubleSpinBox()
            if isinstance(b, QDoubleSpinBox):
                b.setDecimals(3)
                b.setSingleStep(0.01)
            b.setAlignment(Qt.AlignRight)
            b.setRange(lo, hi)
            b.setKeyboardTracking(False)
            b.valueChanged.connect(
                lambda v, k=k: (self.edit if obj else self.change)(**{k: v})
            )
            form.addRow(label, b)
            boxes[k] = b
        return boxes

    def fill(self, boxes, d):
        for k, b in boxes.items():
            b.blockSignals(True)
            if d:
                b.setValue(d[k])
            b.setEnabled(bool(d))
            b.blockSignals(False)

    def selection(self, i):
        o = self.d["objects"][i] if 0 <= i < len(self.d["objects"]) else None
        self.fill(self.attrs, o)
        if o and o["kind"] == "Disk":
            self.attrs["h"].setEnabled(False)
        self.canvas.update()

    def refresh(self, i=0):
        self.timer.stop()
        self.cursor.clear()
        self.samples.clear()
        self.rows.clear()
        self.results.clear()
        self.fill(
            self.sweep,
            {
                k: self.d.get(k, v)
                for k, v in [("start", 1.0), ("end", 1.4), ("count", 5)]
            },
        )
        x, y, a, b = sites(self.d)
        self.sites.setText(f"P ({x}, {y})   A {a}   B {b}")
        self.playing = False
        self.playbutton.setText("▶ Replay")
        self.slider.setRange(0, 0)
        self.time.setText("Step 0")
        self.tree.clear()
        d = self.d
        for j, o in enumerate(d["objects"]):
            self.tree.addItem(f"  {o['kind']} {j + 1}     ·     n {o['n']:g}")
        self.update_symbols()
        self.tree.setCurrentRow(min(i, len(d["objects"]) - 1))
        self.selection(self.tree.currentRow())
        self.fill(self.inputs, d)
        self.guided.setText(f"Slab mode   M{d.get('order', 0)}   +x")
        self.guided.setChecked(d.get("guided", False))
        self.inputs["sy"].setEnabled(not self.guided.isChecked())
        self.pulse.setChecked(bool(d["pulse"]))
        self.dt = d["courant"] * d["dx"] / np.sqrt(2) / 0.299792458
        boundary = "CPML" if d["pml"] else "PEC"
        self.meta.setText(
            f"TMz    ·    {d['nx']} × {d['ny']}    ·    {boundary}    ·    FP32"
        )
        self.cad_button.setText(
            f"Parametric layers  ·  {len(d.get('cad', {}).get('rows', []))}"
        )
        try:
            self.epsilon, self.region = mesh(d)
        except ValueError:
            self.epsilon, self.region = np.ones((d["nx"], d["ny"])), None
        self.overlay = material_overlay(self.epsilon, self.region)
        ppw = d["wavelength"] / d["dx"] / np.sqrt(self.epsilon.max())
        self.info.setText(
            f"{boundary}   ·   PML 0 selects PEC\nΔt   {self.dt:.4f} fs\n{ppw:.1f} cells / shortest λ\n"
            + ("Coarse mesh" if ppw < 10 else "")
        )
        try:
            validate(d)
            self.status.setText("Ready")
            self.valid = True
        except ValueError as exc:
            self.info.setText(self.info.text() + "\n" + str(exc))
            self.valid = False
            self.status.setText("Check grid")
        self.controls()

    def commit(self, d, i=None):
        if self.busy or d == self.d:
            return
        self.undo_stack.append(self.d)
        self.undo_stack = self.undo_stack[-100:]
        self.redo_stack.clear()
        self.d = d
        self.checkpoint()
        self.refresh(self.tree.currentRow() if i is None else i)

    def open_flow(self):
        from .flow_ui import Flow

        Flow(self).exec()

    def open_ports(self):
        from .ports_ui import Ports

        dialog = Ports(self)
        if dialog.exec():
            self.commit(dialog.output)

    def edit_layers(self):
        from .editor import Editor

        dialog = Editor(self)
        if dialog.exec():
            self.commit(dialog.result_doc)

    def change(self, **kw):
        self.commit(self.d | kw)

    def edit(self, **kw):
        i = self.tree.currentRow()
        if i < 0:
            return
        d = deepcopy(self.d)
        o = d["objects"][i]
        o.update(kw)
        if o["kind"] == "Disk":
            o["h"] = o["w"]
        self.commit(d)

    def add(self, *objects):
        self.commit(
            self.d | {"objects": self.d["objects"] + list(objects)},
            len(self.d["objects"]),
        )

    def duplicate(self, n):
        i = self.tree.currentRow()
        if i < 0:
            return
        o = self.d["objects"][i]
        self.add(
            *(
                o | {"x": (o["x"] + (j + 1) * (o["w"] + 5)) % self.d["nx"]}
                for j in range(n)
            )
        )

    def remove(self):
        i = self.tree.currentRow()
        if i >= 0:
            d = deepcopy(self.d)
            d["objects"].pop(i)
            self.commit(d)

    def undo(self):
        if self.undo_stack and not self.busy:
            self.redo_stack.append(self.d)
            self.d = self.undo_stack.pop()
            self.checkpoint()
            self.refresh()

    def redo(self):
        if self.redo_stack and not self.busy:
            self.undo_stack.append(self.d)
            self.d = self.redo_stack.pop()
            self.checkpoint()
            self.refresh()

    def create_template(self, key):
        if self.busy:
            return
        try:
            d = template(key)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            QMessageBox.warning(self, "Template", str(exc))
            return
        if d != self.d and not self.allow_replace():
            return
        self.commit(d, len(d["objects"]) - 1)
        self.tree.setCurrentRow(len(d["objects"]) - 1)
        self.scale.setValue(0.00065)
        self.canvas.home()
        self.group.buttons()[0].click()
        self.views.buttons()[1].click()

    def checkpoint(self):
        dirty = self.saved != self.d
        self.setWindowTitle(
            "Maxwell Studio   /   2D electromagnetics"
            + ("   • Edited" if dirty else "")
        )
        if not self.protect:
            return
        try:
            if dirty:
                self.draft.store(self.d)
            else:
                self.draft.clear()
            self.draft_error = False
        except (OSError, ValueError) as exc:
            self.setWindowTitle("Maxwell Studio   •   Autosave failed")
            if not self.draft_error:
                self.draft_error = True
                QMessageBox.warning(self, "Autosave failed", str(exc))

    def allow_replace(self):
        if not self.protect:
            return True
        if self.saved != self.d:
            answer = QMessageBox.question(
                self,
                "Unsaved project",
                "Save changes to the model and settings? Replay and analysis are not included.",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            if answer == QMessageBox.Cancel or (
                answer == QMessageBox.Save and not self.save()
            ):
                return False
            if answer not in (QMessageBox.Save, QMessageBox.Discard):
                return False
        if self.samples or self.busy:
            return (
                QMessageBox.question(
                    self,
                    "End session",
                    "This stops the run and clears replay and analysis. Export first if needed. Continue?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                == QMessageBox.Yes
            )
        return True

    def recover(self):
        for path in self.draft.candidates():
            try:
                doc = self.draft.read(path)
                answer = QMessageBox.question(
                    self,
                    "Recover project",
                    f"Recover interrupted edits?  {doc['nx']} × {doc['ny']} · {len(doc['objects'])} shapes. Cancel keeps the draft for later.",
                    QMessageBox.Yes | QMessageBox.Discard | QMessageBox.Cancel,
                    QMessageBox.Cancel,
                )
                if answer == QMessageBox.Discard:
                    path.unlink()
                elif answer == QMessageBox.Yes:
                    self.draft.store(doc)
                    self.saved = None
                    self.d = doc
                    self.refresh()
                    self.checkpoint()
                    path.unlink()
                    return
            except (ValueError, TypeError, KeyError, OSError) as exc:
                QMessageBox.warning(self, "Recovery file retained", f"{path} — {exc}")

    def new(self):
        if not self.busy and self.allow_replace():
            d = project() | {"objects": []}
            self.saved = deepcopy(d)
            self.commit(d)
            self.checkpoint()

    def save(self):
        if not self.valid:
            QMessageBox.warning(self, "Save", self.info.text())
            return False
        path = QFileDialog.getSaveFileName(
            self, "Save", "design.mxsim", "Project (*.mxsim)"
        )[0]
        if not path:
            return False
        try:
            atomic_save(path, self.d)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Save", str(exc))
            return False
        self.saved = deepcopy(self.d)
        self.checkpoint()
        return True

    def load(self):
        if self.busy:
            return
        path = QFileDialog.getOpenFileName(self, "Open", "", "Project (*.mxsim)")[0]
        if path:
            try:
                d = json.loads(Path(path).read_text(encoding="utf-8"))
                validate(d)
                if d != self.d and not self.allow_replace():
                    return
                self.saved = deepcopy(d)
                self.commit(d, 0)
                self.checkpoint()
            except (OSError, ValueError, TypeError, KeyError) as exc:
                QMessageBox.warning(self, "Open", str(exc))

    def controls(self):
        for w in [self.left, self.right, self.slider]:
            w.setEnabled(not self.busy)
        self.scan.setEnabled(not self.d.get("guided", False))
        self.runbutton.setEnabled(not self.busy and self.valid)
        self.pausebutton.setEnabled(self.busy)
        self.stopbutton.setEnabled(self.busy)
        for w in [self.gif, self.playbutton]:
            w.setEnabled(bool(self.samples) and not self.busy)
        self.pausebutton.setText("Resume" if self.paused else "Pause")

        self.pausebutton.setVisible(self.busy)
        self.stopbutton.setVisible(self.busy)
        self.runbutton.setVisible(not self.busy)
        self.panel.redraw()

    def start(self, sweep=False):
        if self.busy or not self.valid:
            return
        self.refresh(self.tree.currentRow())
        wavelengths = []
        if sweep:
            a, b, n = [v.value() for v in self.sweep.values()]
            wavelengths = np.linspace(a, b, int(n)).tolist()
            error = next(
                (
                    reason(self.d | {"wavelength": wl})
                    for wl in wavelengths
                    if reason(self.d | {"wavelength": wl})
                ),
                "",
            )
            if a >= b or error:
                QMessageBox.warning(self, "Sweep", error or "From must be below To")
                return
            self.panel.toggle.setChecked(True)
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        d = self.d
        buf = ctx.RawArray("f", d["nx"] * d["ny"])
        self.shared = np.frombuffer(buf, np.float32).reshape(d["nx"], d["ny"])
        self.proc = ctx.Process(
            target=worker, args=(d, buf, child, wavelengths), daemon=True
        )
        self.proc.start()
        child.close()
        self.busy = True
        self.controls()
        self.status.setText("Starting Metal…")
        self.timer.start(25)

    def pause(self):
        self.paused = not self.paused
        self.status.setText("Paused" if self.paused else "Metal GPU")
        self.controls()

    def tick(self):
        if self.playing:
            if self.slider.value() == self.slider.maximum():
                self.play()
            else:
                self.slider.setValue(self.slider.value() + 1)
        elif self.busy and not self.paused:
            if not self.pipe.poll():
                return
            try:
                msg = self.pipe.recv()
                if isinstance(msg, list):
                    self.results.append(msg)
                    self.pipe.send(True)
                    self.panel.redraw()
                    self.status.setText(f"Ports    {msg[0]:.3f} µm")
                    return
                if isinstance(msg, tuple):
                    msg, rows = msg
                    self.rows.extend(rows)
                    self.panel.redraw()
                    self.samples.append((msg, self.shared.copy()))
                    self.pipe.send(True)
                    self.status.setText(
                        f"Metal GPU    {100 * msg / self.d['steps']:.0f}%"
                    )
                    if msg == self.d["steps"] and not reason(self.d):
                        self.status.setText("Air reference…")
                    self.slider.setMaximum(len(self.samples) - 1)
                    self.slider.setValue(len(self.samples) - 1)
                    self.show_frame()
                    return
            except (EOFError, OSError):
                msg = "Worker disconnected"
            self.stop()
            self.status.setText("Complete" if msg is None else "Failed")
            if msg is not None:
                QMessageBox.warning(self, "Metal", msg)

    def stop(self):
        self.timer.stop()
        self.playing = False
        self.playbutton.setText("▶ Replay")
        if self.proc:
            self.pipe.close()
            self.proc.join(0.15)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(1)
            self.proc = None
            self.shared = None
        self.busy = self.paused = False
        self.controls()
        self.status.setText("Stopped")

    def closeEvent(self, e):
        if not self.allow_replace():
            e.ignore()
            return
        try:
            self.draft.clear()
        except OSError as exc:
            QMessageBox.warning(self, "Draft retained", str(exc))
        self.stop()
        e.accept()

    def field(self):
        return self.samples[self.slider.value()][1] if self.samples else None

    def show_frame(self):
        if self.samples:
            n = self.samples[self.slider.value()][0]
            self.time.setText(f"{n} / {self.d['steps']}    ·    {n * self.dt:.2f} fs")
        self.canvas.update()

    def play(self):
        self.playing = not self.playing
        self.playbutton.setText("Pause" if self.playing else "▶ Replay")
        if self.playing:
            if self.slider.value() == self.slider.maximum():
                self.slider.setValue(0)
            self.timer.start(25)
        else:
            self.timer.stop()

    def export(self):
        path = QFileDialog.getSaveFileName(self, "Export", "Ez.gif", "GIF (*.gif)")[0]
        if path:
            try:
                self.write_gif(path)
            except OSError as exc:
                QMessageBox.warning(self, "Export", str(exc))

    def write_gif(self, path):
        from PIL import Image, ImageDraw

        def convert():
            for n, a in self.samples:
                q = image(a, self.scale.value())
                im = Image.frombytes(
                    "RGB",
                    (q.width(), q.height()),
                    bytes(q.bits()),
                    "raw",
                    "RGB",
                    q.bytesPerLine(),
                )
                draw = ImageDraw.Draw(im)
                draw.text(
                    (4, 3),
                    f"Ez  {n * self.dt:.2f} fs   +/- {self.scale.value():g}",
                    fill="white",
                )
                yield im

        seq = convert()
        next(seq).save(
            path, save_all=True, append_images=seq, duration=40, loop=0, disposal=2
        )


def main():
    app = QApplication(sys.argv)
    w = Studio()
    w.show()
    w.recover()
    sys.exit(app.exec())
