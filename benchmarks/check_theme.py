"""Exercise the actual Studio theme buttons with isolated preferences and a Metal sweep."""

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch


def main(root):
    import numpy as np
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox

    from maxwell_mlx.studio.theme import DARK, LIGHT
    from maxwell_mlx.studio.window import Studio

    root.mkdir()
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(root.resolve()))
    app = QApplication([])
    errors = []

    def record(kind, error, trace):
        errors.append(str(error))
        sys.__excepthook__(kind, error, trace)

    sys.excepthook = record
    w = Studio(protect=False)
    w.show()
    app.processEvents()
    assert w.colors is DARK
    data = Path(__file__).resolve().parents[1] / "docs/devlog/gui20_data"
    d = json.loads((data / "project.mxsim").read_text())
    w.commit(d)
    w.scale.setValue(0.00085)
    w.views.buttons()[0].click()
    assert w.panel.isHidden()
    app.processEvents()
    assert w.grab().save(str(root / "design.png"))
    w.views.buttons()[1].click()
    assert w.panel.isVisible()
    start = time.monotonic()
    with patch.object(
        QMessageBox, "warning", side_effect=lambda *a: errors.append(str(a[-1]))
    ):
        w.scan.click()
        w.panel.toggle.setChecked(False)
        switched = False
        while w.busy:
            app.processEvents()
            if len(w.rows) >= 500 and not switched:
                w.pausebutton.click()
                i = w.slider.value()
                last = w.field().copy()
                pid = w.proc.pid
                w.theme.click()
                app.processEvents()
                assert w.colors is LIGHT and w.d == d and i == w.slider.value()
                assert w.paused and pid == w.proc.pid
                np.testing.assert_array_equal(w.field(), last)
                w.theme.click()
                w.pausebutton.click()
                switched = True
            assert not errors, errors
            assert time.monotonic() - start < 180
            time.sleep(0.002)
    assert switched and not errors and len(w.results) == 9 and len(w.rows) == 1400, (
        errors
    )
    baseline = np.loadtxt(data / "ports.csv", skiprows=1, delimiter=",")
    np.testing.assert_allclose(w.results, baseline, rtol=1e-5, atol=1e-12)
    np.testing.assert_array_equal(
        np.array(w.rows)[:, 0],
        np.loadtxt(data / "probe.csv", skiprows=1, delimiter=",")[:, 1],
    )
    for name in ("dark", "light"):
        if name == "light":
            w.theme.click()
        app.processEvents()
        print(name, w.size(), w.minimumSizeHint(), w.canvas.size(), flush=True)
        assert w.grab().save(str(root / (name + ".png")))
    w.views.buttons()[2].click()
    w.panel.toggle.setChecked(True)
    w.theme.click()
    app.processEvents()
    assert not w.inspector.isVisible()
    assert w.grab().save(str(root / "analysis.png"))
    assert all(c.isVisible() and c.data is not None for c in w.panel.charts)
    w.views.buttons()[1].click()
    app.processEvents()
    assert w.inspector.isVisible() and sum(c.isVisible() for c in w.panel.charts) == 2
    w.theme.click()
    w.close()
    second = Studio(protect=False)
    assert second.colors is LIGHT
    second.theme.click()
    second.close()
    third = Studio(protect=False)
    assert third.colors is DARK
    third.close()
    assert not errors, errors
    (root / "check.json").write_text(
        json.dumps(
            {
                "samples": len(w.rows),
                "wavelengths": len(w.results),
                "max_abs_ports_diff": float(abs(w.results - baseline).max()),
                "restored": ["light", "dark"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
