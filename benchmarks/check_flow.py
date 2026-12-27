"""Reproduce the installed Qt dashboard and field integration at two pitches."""

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch


def main():
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QFileDialog

    from maxwell_mlx.studio.flow import analyze
    from maxwell_mlx.studio.flow_ui import Flow
    from maxwell_mlx.studio.photonics import resample
    from maxwell_mlx.studio.window import Studio

    root = Path(sys.argv[1]).resolve()
    root.mkdir()
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(root))
    app = QApplication([])
    w = Studio(protect=False)
    w.show()
    results = {}
    for name in ("original", "optimized"):
        d = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "docs/devlog/gui45_data"
                / f"{name}.mxsim"
            ).read_text()
        )
        w.commit(d)
        app.processEvents()
        dialog = Flow(w)
        dialog.show()
        start = time.monotonic()
        while dialog.proc:
            app.processEvents()
            assert time.monotonic() - start < 180
            time.sleep(0.01)
        app.processEvents()
        assert dialog.export.isEnabled(), dialog.budget.text()
        print(name, dialog.budget.text(), flush=True)
        assert dialog.grab().save(str(root / f"{name}.png"))
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(root)):
            dialog.save()
        next(root.glob("energy-*")).rename(root / name)
        assert (root / name / "fields.npz").is_file()
        results[name] = dialog.t
        dialog.close()
        if name == "original":
            results["straight"] = analyze(d, True)[0]
        results[name + "_20nm"] = analyze(resample(d, 0.02))[0]
    w.close()
    assert all(abs(t["closure"]) < 1e-9 for t in results.values())
    assert abs(results["straight"]["side"]) < 1e-4
    (root / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
