"""Exercise installed Studio in independent processes with temporary settings."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch


def check(root, stage):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    from maxwell_mlx.studio.model import TEMPLATES, template
    from maxwell_mlx.studio.window import Studio

    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(root))
    app = QApplication([])
    w = Studio()
    w.show()
    app.processEvents()
    saved = root / "manual.mxsim"
    if stage == "crash":
        w.create_template("layered")
        with patch.object(
            QFileDialog, "getSaveFileName", return_value=(str(saved), "")
        ):
            assert w.save()
        w.change(steps=1234)
        other = Studio()
        assert list(other.draft.candidates()) == []
        assert w.draft.path.exists()
        os._exit(23)

    assert json.loads(saved.read_text()) == template("layered")
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Cancel):
        w.recover()
    assert len(list(w.draft.candidates())) == 1
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
        w.recover()
    assert w.d == template("layered") | {"steps": 1234}
    assert w.draft.path.exists()
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Cancel):
        w.new()
        assert not w.close() and w.d["steps"] == 1234
    with (
        patch.object(QMessageBox, "question", return_value=QMessageBox.Save),
        patch.object(QFileDialog, "getSaveFileName", return_value=("", "")),
    ):
        assert not w.close()
    with patch.object(
        QFileDialog, "getSaveFileName", return_value=(str(root / "restored.mxsim"), "")
    ):
        assert w.save() and not w.draft.path.exists()
    assert json.loads(saved.read_text())["steps"] == 1500
    assert json.loads((root / "restored.mxsim").read_text())["steps"] == 1234
    w.change(sx=1)
    assert not w.valid and w.draft.read(w.draft.path)["sx"] == 1
    w.undo()
    assert not w.draft.path.exists()
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Discard):
        for action, key in zip(w.templates.menu().actions(), TEMPLATES, strict=True):
            action.trigger()
            assert w.d == template(key) and w.valid
        assert w.close()
    assert not list(w.draft.directory.glob("*.mxsim"))
    broken = w.draft.directory / "broken.mxsim"
    broken.write_text("{")
    w = Studio()
    with patch.object(QMessageBox, "warning") as warn:
        w.recover()
        assert warn.called and broken.read_text() == "{"
    broken.unlink()
    w.show()
    errors = []
    with (
        patch.object(
            QMessageBox,
            "warning",
            side_effect=lambda *args: errors.append(str(args[-1])),
        ),
        patch.object(
            QMessageBox,
            "question",
            side_effect=lambda *args: (
                QMessageBox.Discard if args[1] == "Unsaved project" else QMessageBox.Yes
            ),
        ),
    ):
        for k in TEMPLATES:
            w.create_template(k)
            w.start()
            start = time.monotonic()
            while w.busy:
                app.processEvents()
                assert time.monotonic() - start < 180
                time.sleep(0.002)
            assert not errors and len(w.rows) == w.d["steps"], errors
            print(k, len(w.rows), flush=True)
            if k == "layered":
                app.processEvents()
                assert w.grab().save(str(root / "studio.png"))
        assert w.close()
    print(
        "Recovery, cancel, discard, invalid draft, isolation, save and all five runs passed."
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 2:
        root.mkdir()
        result = subprocess.run(
            [sys.executable, "-I", __file__, str(root), "crash"], check=False
        )
        assert result.returncode == 23, result
        check(root, "restore")
    else:
        check(root, "crash")
