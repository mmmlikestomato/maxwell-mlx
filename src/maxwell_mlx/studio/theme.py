"""Appearance only. No project values or field color limits live here."""

from string import Template

from PySide6.QtCore import QSettings, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFrame, QGraphicsDropShadowEffect, QHBoxLayout

DARK = {
    "base": "#19191c",
    "bar": "#2b2b2f",
    "side": "#232327",
    "line": "#3a3b40",
    "text": "#f5f5f7",
    "sub": "#b3b4be",
    "muted": "#8f909a",
    "control": "#36363b",
    "hover": "#494951",
    "select": "#29496c",
    "blue": "#63b2ff",
    "plot": "#202024",
    "curve": "#63d6ff",
    "orange": "#ffb363",
    "glass": "#ea3b3d45",
    "shine": "#f54a4c55",
    "rim": "#656770",
    "green": "#6ad99a",
}
LIGHT = {
    "base": "#eceef2",
    "bar": "#f8f8fa",
    "side": "#f6f6f8",
    "line": "#dcdde3",
    "text": "#19191e",
    "sub": "#555762",
    "muted": "#777982",
    "control": "#e7e8ee",
    "hover": "#d9dce6",
    "select": "#d8eaff",
    "blue": "#0062c7",
    "plot": "#ffffff",
    "curve": "#006ace",
    "orange": "#b64700",
    "glass": "#ece6e8ed",
    "shine": "#f9ffffff",
    "rim": "#d1d3da",
    "green": "#147342",
}

CSS = Template("""
QWidget {color:$text;font-size:13px;background:transparent}
QWidget#studio{background:$base}
QFrame#top{background:$bar;border-bottom:1px solid $line}
QWidget#side,QScrollArea{background:$side;border:none}
QLabel#brand{font-size:17px;font-weight:700}
QLabel#heading{font-size:18px;font-weight:600;padding:3px 0}
QLabel[title="true"]{font-size:12px;font-weight:600;color:$sub;padding:4px 0}
QLabel#detail{color:$sub;font-size:12px}
QLabel#status{color:$green;font-weight:600}
QLabel#metric{color:$blue;font-size:21px;font-weight:600}
QLabel#transmission{color:$orange;font-size:21px;font-weight:600}
QPushButton{padding:5px 9px;border:1px solid transparent;border-radius:8px;font-weight:500;background:$control;min-height:17px}
QPushButton[flatTool="true"]{background:transparent;padding:5px 7px}
QPushButton:hover{background:$hover}
QPushButton:checked{background:$select;color:$blue;font-weight:600}
QPushButton#go:enabled{background:#0875e5;color:white;font-weight:600;padding:6px 16px;border-radius:15px}
QPushButton#go:hover{background:#0067cc}
QPushButton:disabled{color:$muted}
QFrame#segment{background:$control;border-radius:10px}
QFrame#segment QPushButton{padding:4px 15px;background:transparent}
QFrame#segment QPushButton:checked{background:$side;border:1px solid $line}
QFrame#float{background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 $shine,stop:1 $glass);border-radius:20px;border:1px solid $rim}
QFrame#float QPushButton{background:transparent;border-radius:13px;padding:4px 7px}
QFrame#float QPushButton:hover{background:$hover}
QFrame#float QPushButton:checked{background:#096ed3;color:white}
QSpinBox,QDoubleSpinBox{background:$control;border:1px solid transparent;border-radius:6px;padding:4px 6px;min-height:17px;selection-background-color:#0973dc;selection-color:white}
QSpinBox:focus,QDoubleSpinBox:focus,QPushButton:focus{border:1px solid $blue}
QListWidget{background:transparent;border:0;outline:none}
QListWidget::item{border-radius:8px;padding:8px}
QListWidget::item:selected{background:$select;color:$text}
QListWidget::item:hover:!selected{background:$control}
QSlider::groove:horizontal{height:4px;background:$rim;border-radius:2px}
QSlider::sub-page:horizontal{background:#1687f9;border-radius:2px}
QSlider::handle:horizontal{background:white;border:1px solid #999ba6;width:12px;margin:-5px 0;border-radius:7px}
QScrollBar:vertical{background:transparent;width:8px}
QScrollBar::handle:vertical{background:$rim;border-radius:4px;min-height:30px}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{height:0}
QToolTip{color:$text;background:$side;border:1px solid $line;padding:5px}
QMenu{background:$side;color:$text;padding:5px;border:1px solid $line}
QMenu::item{padding:7px 15px}
QMenu::item:selected{background:$select}
QMessageBox,QFileDialog{background:$side}
""")

PATHS = {
    "Select": "M4 3L7 20L11 15L15 22L18 20L14 13L21 12Z",
    "Box": "M6 4H18Q20 4 20 6V18Q20 20 18 20H6Q4 20 4 18V6Q4 4 6 4Z",
    "Disk": "M12 3a9 9 0 1 1 0 18a9 9 0 1 1 0 -18",
    "Probe": "M12 5a7 7 0 1 1 0 14a7 7 0 1 1 0 -14M12 2V7M12 17V22M2 12H7M17 12H22M12 11V13",
    "Pan": "M2 12H22M12 2V22M5 9L2 12L5 15M19 9L22 12L19 15M9 5L12 2L15 5M9 19L12 22L15 19",
    "Source": "M12 11V13M8 8Q4 12 8 16M16 8Q20 12 16 16M5 5Q-2 12 5 19M19 5Q26 12 19 19",
    "Fit": "M9 4H4V9M15 4H20V9M4 15V20H9M15 20H20V15",
    "New": "M12 4V20M4 12H20",
    "Open": "M2 19V5H9L12 8H21V11M2 19L5 11H23L20 19Z",
    "Save": "M4 14V20H20V14M12 3V15M7 10L12 15L17 10",
    "Undo": "M9 4L3 10L9 16M3 10H15Q21 10 21 17V19",
    "Redo": "M15 4L21 10L15 16M21 10H9Q3 10 3 17V19",
    "Light": "M12 7a5 5 0 1 1 0 10a5 5 0 1 1 0 -10M12 1V4M12 20V23M1 12H4M20 12H23M4 4L6 6M18 18L20 20M4 20L6 18M18 6L20 4",
    "Dark": "M20 16A9 9 0 1 1 9 3Q7 17 20 16Z",
    "Export": "M4 11V21H20V11M12 15V2M7 7L12 2L17 7",
}


def icon(key, color):
    result = QIcon()
    for state, ink in [(QIcon.Off, color), (QIcon.On, "white")]:
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{PATHS[key]}" stroke="{ink}" fill="none" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/></svg>'
        pix = QPixmap(48, 48)
        pix.fill(Qt.transparent)
        painter = QPainter(pix)
        QSvgRenderer(svg.encode()).render(painter)
        painter.end()
        pix.setDevicePixelRatio(2)
        result.addPixmap(pix, QIcon.Normal, state)
    return result


def symbol(button, key):
    button.setProperty("symbol", key)
    button.setProperty("flatTool", True)
    button.setToolTip(key)
    button.setAccessibleName(key)
    button.setIconSize(QSize(18, 18))


def strip(layout, name):
    frame = QFrame()
    frame.setObjectName(name)
    bar = QHBoxLayout(frame)
    bar.setSpacing(3)
    if name == "float":
        bar.setContentsMargins(8, 6, 8, 6)
        shadow = QGraphicsDropShadowEffect(frame)
        shadow.setBlurRadius(14)
        shadow.setOffset(0, 3)
        shadow.setColor(QColor(0, 0, 0, 49))
        frame.setGraphicsEffect(shadow)
    elif name == "segment":
        bar.setContentsMargins(3, 3, 3, 3)
    else:
        bar.setContentsMargins(16, 10, 16, 10)
    layout.addWidget(frame)
    return bar


def settings():
    return QSettings(
        QSettings.IniFormat, QSettings.UserScope, "MaxwellStudio", "Appearance"
    )
