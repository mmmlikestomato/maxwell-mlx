"""Run native Qt, exercise editing, and compare live Metal frames with standard FDTD."""

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np


def main(root):
    from PIL import Image
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    from maxwell_mlx.studio.model import material, project
    from maxwell_mlx.studio.window import Studio

    root.mkdir(exist_ok=False)
    errors = []
    app = QApplication([])
    w = Studio(protect=False)
    w.show()
    sys.excepthook = lambda kind, error, trace: errors.append(repr(error))
    app.processEvents()
    w.new()
    w.tool = "Box"
    c = w.canvas
    QTest.mousePress(c, Qt.LeftButton, pos=c.pos(0, 95).toPoint())
    QTest.mouseRelease(c, Qt.LeftButton, pos=c.pos(320, 105).toPoint())
    assert w.d["objects"][0]["kind"] == "Box"
    w.edit(n=1.8)
    w.duplicate(2)
    assert len(w.d["objects"]) == 3
    w.undo()
    w.redo()
    w.undo()
    guide = w.d
    w.tool = "Select"
    w.group.buttons()[0].setChecked(True)
    w.grid.setChecked(True)
    app.processEvents()
    w.grab().save(str(root / "editor.png"))
    w.grid.setChecked(False)

    def wait(cond):
        deadline = time.monotonic() + 45
        while not cond():
            app.processEvents()
            assert not errors, errors
            assert time.monotonic() < deadline
            time.sleep(0.002)

    records = []
    with patch.object(
        QMessageBox, "warning", side_effect=lambda *args: errors.append(str(args[-1]))
    ):
        for name, d in [
            ("rods", project()),
            ("guide", guide),
            ("pec", project() | {"steps": 127, "pml": 0, "pulse": 1}),
        ]:
            w.commit(d)
            path = str(root / (name + ".mxsim"))
            with patch.object(QFileDialog, "getSaveFileName", return_value=(path, "")):
                w.save()
            w.new()
            with patch.object(QFileDialog, "getOpenFileName", return_value=(path, "")):
                w.load()
            assert w.d == d
            w.scale.setValue(0.00035 if name == "guide" else 0.00085)
            w.start()
            wait(lambda: len(w.samples) >= 4)
            w.pause()
            count = len(w.samples)
            until = time.monotonic() + 0.2
            wait(lambda until=until: time.monotonic() > until)
            assert len(w.samples) == count
            w.pause()
            start = time.monotonic()
            wait(lambda d=d: len(w.samples) >= int(0.8 * d["steps"] / d["stride"]))
            w.grab().save(str(root / (name + ".png")))
            wait(lambda: not w.busy)
            elapsed = time.monotonic() - start
            assert w.samples[-1][0] == d["steps"]
            w.play()
            wait(lambda: w.slider.value() >= 2)
            w.play()
            if name != "pec":
                gif = root / (name + ".gif")
                w.write_gif(str(gif))
                with Image.open(gif) as im:
                    assert im.n_frames == len(w.samples)
                    for i in range(im.n_frames):
                        im.seek(i)
                        im.load()

            import mlx.core as mx

            from maxwell_mlx.core import (
                ContinuousWave,
                GaussianPulse,
                PointSource2D,
                YeeGrid2D,
            )
            from maxwell_mlx.fdtd import FDTD2D

            mx.set_default_device(mx.gpu)
            f = 1 / d["wavelength"]
            g = YeeGrid2D(
                d["nx"],
                d["ny"],
                d["dx"],
                courant=d["courant"],
                npml_x=d["pml"],
                npml_y=d["pml"],
            )
            src = PointSource2D(
                d["sx"],
                d["sy"],
                GaussianPulse(f, f * 0.4) if d["pulse"] else ContinuousWave(f),
            )
            ref = FDTD2D(g, eps_r=material(d)).run(
                d["steps"], sources=[src], snapshot_every=1
            )
            err = max(
                float(
                    np.linalg.norm(a - ref.snapshots[n - 1])
                    / max(np.linalg.norm(ref.snapshots[n - 1]), 1e-20)
                )
                for n, a in w.samples
            )
            record = {
                "case": name,
                "frames": len(w.samples),
                "max_relative_l2": err,
                "post_resume_frames_s": (len(w.samples) - count) / elapsed,
            }
            print(record, flush=True)
            records.append(record)
            assert err < 1e-4
            del ref
        w.start()
        wait(lambda: len(w.samples) >= 2)
        proc = w.proc
        w.stop()
        assert not proc.is_alive()
    w.close()
    (root / "result.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
