"""Desktop integration and quantitative comparison against the standard solver."""

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np


def main(root):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox

    from maxwell_mlx.studio.diagnostics import sites
    from maxwell_mlx.studio.model import material
    from maxwell_mlx.studio.window import Studio

    root.mkdir()
    app = QApplication([])
    errors = []
    sys.excepthook = lambda kind, error, trace: errors.append(str(error))
    w = Studio(protect=False)
    w.show()
    app.processEvents()
    for tool, x, y in [("Probe", 207, 100), ("A", 102, 100), ("B", 225, 100)]:
        next(b for b in w.group.buttons() if b.text() == tool).click()
        QTest.mouseClick(w.canvas, Qt.LeftButton, pos=w.canvas.pos(x, y).toPoint())
    assert sites(w.d) == (207, 100, 102, 225)
    w.change(steps=1400, stride=10, count=9)
    w.scale.setValue(0.00085)
    w.group.buttons()[0].click()
    start = time.monotonic()
    with patch.object(
        QMessageBox, "warning", side_effect=lambda *args: errors.append(str(args[-1]))
    ):
        w.scan.click()
        w.panel.toggle.setChecked(False)
        snap = False
        while w.busy:
            app.processEvents()
            if not snap and len(w.rows) >= 1100:
                w.grab().save(str(root / "live.png"))
                snap = True
            assert not errors, errors
            assert time.monotonic() - start < 180
            time.sleep(0.002)
    assert not errors, errors
    assert len(w.results) == 9 and len(w.rows) == 1400
    w.panel.toggle.setChecked(True)
    app.processEvents()
    w.grab().save(str(root / "sweep.png"))
    w.panel.write(root)
    d = w.d
    w.close()
    import mlx.core as mx

    from maxwell_mlx.core import ContinuousWave, PointSource2D, YeeGrid2D
    from maxwell_mlx.fdtd import FDTD2D

    mx.set_default_device(mx.gpu)
    g = YeeGrid2D(
        d["nx"],
        d["ny"],
        d["dx"],
        courant=d["courant"],
        npml_x=d["pml"],
        npml_y=d["pml"],
    )
    src = PointSource2D(d["sx"], d["sy"], ContinuousWave(1 / d["wavelength"]))
    ref = FDTD2D(g, eps_r=material(d)).run(d["steps"], sources=[src], snapshot_every=1)
    x, y, a, b = sites(d)
    row = np.array(w.rows)
    probe = np.array([v[x, y] for v in ref.snapshots])
    err = np.linalg.norm(probe - row[:, 0]) / np.linalg.norm(probe)
    assert err < 1e-4
    m = d["pml"] + 1
    e = (ref.snapshots[-1] + ref.snapshots[-2]) * 0.5
    power = np.array(
        [
            -g.dx
            * np.sum(
                (e[i, m:-m] + e[i + 1, m:-m]) * 0.5 * ref.final_fields["Hy"][i, m:-m]
            )
            for i in [a, b]
        ]
    )
    diff = np.linalg.norm(row[-1, 1:] - power) / np.linalg.norm(power)
    assert diff < 1e-4, diff
    from maxwell_mlx.studio.diagnostics import ratios
    from maxwell_mlx.studio.model import compute

    empty = d | {"objects": []}
    ph = compute(empty)
    base = ratios(empty, ph, compute(empty))
    assert base[-2:] == [0, 1]
    longer = d | {"steps": 2800}
    long_result = ratios(longer, compute(longer), compute(longer | {"objects": []}))
    stats = {
        "probe_relative_l2": float(err),
        "power_relative_l2": float(diff),
        "empty_R_T": base[-2:],
        "long_2800": long_result,
    }
    print(stats)
    (root / "check.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
