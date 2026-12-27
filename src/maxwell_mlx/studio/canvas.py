import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .diagnostics import sites


def image(a, scale):
    stops = np.array(
        [[179, 248, 255], [0, 157, 221], [8, 20, 37], [247, 110, 52], [255, 238, 156]]
    )
    lut = np.stack(
        [np.interp(np.arange(257), [0, 64, 128, 192, 256], c) for c in stops.T], axis=1
    ).astype("uint8")
    rgb = np.ascontiguousarray(
        lut[np.clip(128 + 128 * a.T[::-1] / scale, 0, 256).astype(int)]
    )
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def material_overlay(e, region):
    if region is None:
        return None
    edge = np.zeros_like(region)
    edge[1:] |= e[1:] != e[:-1]
    edge[:, 1:] |= e[:, 1:] != e[:, :-1]
    w, h = e.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[region.T[::-1]] = [255, 181, 77, 65]
    rgba[edge.T[::-1]] = [188, 230, 255, 140]
    return QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()


class Canvas(QWidget):
    def __init__(self, owner):
        super().__init__()
        self.ui = owner
        self.setMouseTracking(True)
        self.setMinimumSize(420, 340)
        self.drag = None
        self.home()

    def home(self):
        self.zoom = 1.0
        self.pan = QPointF()
        self.update()

    def layout_grid(self):
        d = self.ui.d
        self.s = (
            min(
                (self.width() - 88) / (d["nx"] - 1),
                (self.height() - 62) / (d["ny"] - 1),
            )
            * self.zoom
        )
        self.base = (
            QPointF(
                (self.width() - self.s * (d["nx"] - 1)) / 2,
                (self.height() - 12 + self.s * (d["ny"] - 1)) / 2,
            )
            + self.pan
        )

    def pos(self, x, y):
        return self.base + QPointF(x * self.s, -y * self.s)

    def cell(self, p):
        d = self.ui.d
        a = QPointF(p) - self.base
        return (
            max(0, min(d["nx"] - 1, round(a.x() / self.s))),
            max(0, min(d["ny"] - 1, round(-a.y() / self.s))),
        )

    def wheelEvent(self, e):
        self.layout_grid()
        x, y = self.cell(e.position())
        old = self.pos(x, y)
        self.zoom = max(
            0.6, min(18, self.zoom * 1.18 ** (1 if e.angleDelta().y() > 0 else -1))
        )
        self.layout_grid()
        self.pan += old - self.pos(x, y)
        self.update()

    def mousePressEvent(self, e):
        self.layout_grid()
        x, y = self.cell(e.position())
        u = self.ui
        if e.button() != Qt.LeftButton or u.tool == "Pan":
            self.drag = ("pan", e.position(), self.pan)
        elif not u.busy:
            if u.tool in ("Probe", "A", "B"):
                points = list(sites(u.d))
                if u.tool == "Probe":
                    points[:2] = [x, y]
                else:
                    points[2 if u.tool == "A" else 3] = x
                u.change(monitors=points)
            elif u.tool == "Source":
                u.change(sx=max(1, x), sy=max(1, y))
            elif u.tool == "Select":
                for i, o in reversed(list(enumerate(u.d["objects"]))):
                    if abs(x - o["x"]) * 2 <= o["w"] and abs(y - o["y"]) * 2 <= o["h"]:
                        u.tree.setCurrentRow(i)
                        self.drag = ("move", x - o["x"], y - o["y"])
                        return
                u.tree.setCurrentRow(-1)
            else:
                self.drag = (u.tool, x, y)
                self.end = (x, y)
        self.update()

    def leaveEvent(self, event):
        self.ui.cursor.clear()

    def readout(self, point):
        x, y = self.cell(point)
        u = self.ui
        a = u.field()
        u.cursor.setText(
            f"{x * u.d['dx']:.3f}, {y * u.d['dx']:.3f} µm"
            + (f"    Ez {a[x, y]:+.4g}" if a is not None else "")
        )

    def mouseMoveEvent(self, e):
        self.readout(e.position())
        x, y = self.cell(e.position())
        if self.drag:
            kind, b, c = self.drag
            if kind == "pan":
                self.pan = c + e.position() - b
            else:
                self.end = (x, y)
            self.update()

    def mouseReleaseEvent(self, e):
        if not self.drag:
            return
        kind, b, c = self.drag
        self.drag = None
        u = self.ui
        x, y = self.cell(e.position())
        if kind == "move" and not u.busy:
            u.edit(
                x=max(0, min(u.d["nx"] - 1, x - b)), y=max(0, min(u.d["ny"] - 1, y - c))
            )
        elif kind in ("Disk", "Box") and not u.busy:
            w = max(2, abs(x - b))
            u.add(
                {
                    "kind": kind,
                    "x": (x + b) // 2,
                    "y": (y + c) // 2,
                    "w": w,
                    "h": w if kind == "Disk" else max(2, abs(y - c)),
                    "n": 1.5,
                }
            )
        self.update()

    def paintEvent(self, event):
        self.layout_grid()
        if self.underMouse():
            self.readout(self.mapFromGlobal(self.cursor().pos()))
        u = self.ui
        d = u.d
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#0c1018"))
        p.drawRoundedRect(self.rect(), 14, 14)
        p.setBrush(Qt.NoBrush)
        nx, ny = d["nx"] - 1, d["ny"] - 1
        box = QRectF(self.pos(0, ny), self.pos(nx, 0))
        p.save()
        p.setClipRect(box)
        a = u.field()
        if a is None:
            a = (u.epsilon - 1) * 0.025
            p.drawImage(
                box.adjusted(-self.s / 2, -self.s / 2, self.s / 2, self.s / 2),
                image(-a, 0.14),
            )
        else:
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(
                box.adjusted(-self.s / 2, -self.s / 2, self.s / 2, self.s / 2),
                image(a, u.scale.value()),
            )
        if u.overlay is not None:
            p.drawImage(
                box.adjusted(-self.s / 2, -self.s / 2, self.s / 2, self.s / 2),
                u.overlay,
            )
        delta = 1 if self.s > 10 else max(1, round(56 / self.s))
        if u.grid.isChecked():
            p.setPen(QColor(160, 196, 230, 32))
            for x in range(0, nx + 1, delta):
                p.drawLine(self.pos(x, 0), self.pos(x, ny))
            for y in range(0, ny + 1, delta):
                p.drawLine(self.pos(0, y), self.pos(nx, y))
        m = d["pml"]
        p.setPen(QPen(QColor("#67839e"), 1, Qt.DashLine))
        if 2 * m < min(nx, ny):
            p.drawRect(QRectF(self.pos(m, ny - m), self.pos(nx - m, m)))
        p.setRenderHint(QPainter.Antialiasing)
        for i, o in enumerate(d["objects"]):
            p.setPen(
                QPen(QColor("#55f1cd" if i == u.tree.currentRow() else "#c0ccdf"), 1.4)
            )
            r = QRectF(0, 0, o["w"] * self.s, o["h"] * self.s)
            r.moveCenter(self.pos(o["x"], o["y"]))
            (p.drawEllipse if o["kind"] == "Disk" else p.drawRect)(r)
        p.setPen(QPen(QColor("#60ffcb"), 2))
        if d.get("guided"):
            p.drawLine(self.pos(d["sx"], m + 1), self.pos(d["sx"], ny - m - 1))
            p.drawText(
                self.pos(d["sx"], ny - m) + QPointF(3, -4), f"M{d.get('order', 0)} →"
            )
        else:
            p.drawEllipse(self.pos(d["sx"], d["sy"]), 5, 5)
        if self.drag and self.drag[0] in ("Disk", "Box"):
            p.drawRect(
                QRectF(self.pos(*self.drag[1:]), self.pos(*self.end)).normalized()
            )
        x, y, a, b = sites(d)
        for col, xx, label in [("#66e7cf", a, "A"), ("#ffac6a", b, "B")]:
            p.setPen(QPen(QColor(col), 1.7, Qt.DashLine))
            p.drawLine(self.pos(xx + 0.5, m + 1), self.pos(xx + 0.5, ny - m - 1))
            p.drawText(self.pos(xx, ny - m) + QPointF(-4, -5), label)
        p.setPen(QPen(QColor("white"), 2))
        p.drawEllipse(self.pos(x, y), 4, 4)
        p.drawText(self.pos(x, y) + QPointF(7, -7), "P")
        p.restore()
        p.setPen(QColor("#49617b"))
        p.drawRect(box)
        p.setPen(QColor("#9aafc9"))
        tick = max(1, round(90 / self.s))
        for x in range(0, nx + 1, tick):
            p.drawText(self.pos(x, 0) + QPointF(-8, 21), f"{x * d['dx']:.2f}")
        for y in range(0, ny + 1, tick):
            p.drawText(self.pos(0, y) + QPointF(-36, 4), f"{y * d['dx']:.2f}")
        p.drawText(12, 21, "µm")
        p.end()
