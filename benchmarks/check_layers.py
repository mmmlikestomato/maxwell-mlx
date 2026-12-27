"""Run with Studio installed, passing a new output directory."""

import sys
from pathlib import Path


def main():
    import numpy as np
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from maxwell_mlx.studio.editor import Editor
    from maxwell_mlx.studio.model import frames, material
    from maxwell_mlx.studio.window import Studio

    out = Path(sys.argv[1])
    out.mkdir()
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(out.resolve()))
    app = QApplication([])
    w = Studio(protect=False)
    w.show()
    app.processEvents()
    dlg = Editor(w)
    dlg.show()
    app.processEvents()
    dlg.add("Box")
    dlg.transform("Copy")
    assert len(dlg.rows()) == 2
    dlg.transform("Delete")
    dlg.add("Arc")
    dlg.place(7, 4)
    dlg.trace.setChecked(True)
    dlg.vertices = [(9, 4), (10, 4), (9, 5)]
    dlg.trace.setChecked(False)
    dlg.add("Region")
    dlg.place(6, 5)
    dlg.transform("Lock")
    dlg.transform("Delete")
    assert len(dlg.rows()) == 4
    dlg.transform("Unlock")
    dlg.table.selectAll()
    dlg.transform("Group")
    dlg.transform("Mirror X")
    dlg.table.clearSelection()
    assert dlg.render(), dlg.note.text()
    app.processEvents()
    assert dlg.grab().save(str(out / "layers.png"))
    dlg.accept()
    w.commit(dlg.result_doc)
    app.processEvents()
    assert w.valid and w.region.any()
    w.undo()
    assert "cad" not in w.d
    w.redo()
    assert w.d == dlg.result_doc
    e = material(w.d)
    assert np.array_equal(e, w.epsilon)
    result = list(frames(w.d | {"steps": 64, "stride": 8}))
    assert np.isfinite(result[-1][1]).all() and np.any(result[-1][1])
    print("Qt layers, undo/redo, grid and Metal passed", result[-1][0])
    import time
    from unittest.mock import patch

    from PySide6.QtWidgets import QMessageBox

    from maxwell_mlx.studio.cad import BASE
    from maxwell_mlx.studio.model import template
    from maxwell_mlx.studio.recovery import Draft, atomic_save

    w.commit(
        template("layered") | {"objects": [], "sy": 60, "monitors": [245, 140, 82, 257]}
    )
    bend = Editor(w)
    bend.show()
    app.processEvents()
    bend.params.setPlainText("core = 1.95\nwidth = 480nm\nr = 1.6um\nlead = 6.4-r")
    guide = BASE | {"Index": "core", "Height": "width"}
    arc = guide | {"Kind": "Arc", "Width": "2*r", "Y": "4"}
    bend.populate(
        [
            BASE | {"Width": "12.8", "Height": "8", "X": "6.4", "Index": "Glass"},
            guide | {"X": "lead/2", "Y": "4-r", "Width": "lead"},
            arc | {"X": "lead", "Angle": "-90", "Points": "90"},
            arc | {"X": "6.4+r", "Angle": "180", "Points": "-90"},
            guide | {"X": "12.8-lead/2", "Y": "4+r", "Width": "lead"},
        ]
    )
    assert bend.render(), bend.note.text()
    app.processEvents()
    assert bend.grab().save(str(out / "bend.png"))
    bend.accept()
    path = out / "bend.mxsim"
    atomic_save(path, bend.result_doc)
    w.commit(Draft.read(path))
    assert w.d == bend.result_doc
    e = material(w.d)
    assert e[60, 60] > 3 and e[160, 100] > 3 and e[260, 140] > 3
    with patch.object(QMessageBox, "warning") as warn:
        w.start()
        start = time.monotonic()
        while w.busy:
            app.processEvents()
            assert time.monotonic() - start < 180
            time.sleep(0.002)
        assert not warn.called, warn.call_args
    assert len(w.rows) == 1500 and np.abs(w.field()[245, 134:147]).max() > 0
    app.processEvents()
    assert w.grab().save(str(out / "field.png"))
    print("S bend, reload, Metal steps", len(w.rows))
    w.close()


if __name__ == "__main__":
    main()
