"""Reproduce the two-port sweep and matched TMz time-domain comparison."""

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np


def animate(out, pairs, dt):
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    from maxwell_mlx.studio.canvas import image

    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 16)
    small = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 13)

    def frame(i):
        result = Image.new("RGB", (1072, 420), "#09121e")
        draw = ImageDraw.Draw(result)
        for j, (samples, overlay) in enumerate(pairs):
            k, a = samples[i]
            q = image(a, 0.00065)
            im = Image.frombytes(
                "RGB",
                (q.width(), q.height()),
                bytes(q.bits()),
                "raw",
                "RGB",
                q.bytesPerLine(),
            )
            im = im.resize((516, 324), Image.Resampling.BILINEAR)
            mask = Image.frombytes(
                "RGBA",
                (overlay.width(), overlay.height()),
                bytes(overlay.bits()),
                "raw",
                "RGBA",
                overlay.bytesPerLine(),
            )
            mask = mask.resize(im.size, Image.Resampling.BILINEAR)
            im.paste(mask, mask=mask)
            x = 14 + j * 528
            result.paste(im, (x, 44))
            draw.text(
                (x, 14),
                ["Original   /   90° + 90°", "Selected   /   45° + 45°"][j],
                font=font,
                fill=["#73dbff", "#ffbd77"][j],
            )
        draw.text(
            (14, 383),
            f"TMz   ·   1550 nm     |     {k * dt:6.2f} fs     |     12.8 × 8.0 µm     |     Ez   −0.00065  cyan    /    +0.00065  orange    (a.u.)",
            font=small,
            fill="#d5e6f4",
        )
        return result

    assert [k for k, _ in pairs[0][0]] == [k for k, _ in pairs[1][0]]
    seq = (frame(i) for i in range(len(pairs[0][0])))
    next(seq).save(
        out / "propagation.gif",
        save_all=True,
        append_images=seq,
        duration=50,
        loop=0,
        disposal=2,
    )
    with Image.open(out / "propagation.gif") as im:
        for i in range(im.n_frames):
            im.seek(i)
            im.load()
        print("frames", im.n_frames, flush=True)


def main():
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    from maxwell_mlx.studio.photonics import matrix, resample
    from maxwell_mlx.studio.ports_ui import Ports
    from maxwell_mlx.studio.recovery import atomic_save
    from maxwell_mlx.studio.window import Studio

    out = Path(sys.argv[1]).resolve()
    out.mkdir()
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(out))
    app = QApplication([])
    w = Studio(protect=False)
    w.show()

    def wait(busy):
        start = time.monotonic()
        while busy():
            app.processEvents()
            assert time.monotonic() - start < 300
            time.sleep(0.005)
        app.processEvents()

    d = json.loads(
        (
            Path(__file__).resolve().parents[1] / "docs/devlog/gui35_data/bend.mxsim"
        ).read_text()
    )
    d.update(monitors=[245, 140, 56, 264], order=0)
    w.commit(d)
    app.processEvents()
    dialog = Ports(w)
    dialog.show()
    app.processEvents()
    dialog.key.setCurrentText("S bend °")
    dialog.run()
    wait(lambda: dialog.proc is not None)
    assert len(dialog.rows) == 25, dialog.note.text()
    print(dialog.status.text(), dialog.note.text(), flush=True)
    assert dialog.status.text().endswith("45")
    assert dialog.grab().save(str(out / "ports.png"))
    with patch.object(
        QFileDialog, "getSaveFileName", return_value=(str(out / "scan.csv"), "")
    ):
        dialog.save()
    dialog.apply_best()
    pairs = []
    for label, q in [("original", d), ("optimized", dialog.output)]:
        atomic_save(out / f"{label}.mxsim", q)
        w.commit(q)
        with patch.object(QMessageBox, "warning") as warn:
            w.start()
            wait(lambda: w.busy)
            assert not warn.called, warn.call_args
        assert len(w.rows) == 1500
        assert w.grab().save(str(out / f"{label}.png"))
        pairs.append((list(w.samples), w.overlay.copy()))
        print(label, len(w.samples), flush=True)
    animate(out, pairs, w.dt)
    w.close()
    convergence = []
    for pitch in [0.04, 0.032, 0.025, 0.02]:
        for label, q in [("original", d), ("optimized", dialog.output)]:
            u = resample(q, pitch)
            z = matrix(u, 1.55)
            convergence.append(
                {
                    "dx": pitch,
                    "case": label,
                    "T": float(abs(z[1, 0]) ** 2),
                    "R": float(abs(z[0, 0]) ** 2),
                    "phase": float(np.angle(z[1, 0])),
                    "reciprocity": float(abs(z[0, 1] - z[1, 0])),
                }
            )
            print(convergence[-1], flush=True)
    (out / "convergence.json").write_text(json.dumps(convergence, indent=2))


if __name__ == "__main__":
    main()
