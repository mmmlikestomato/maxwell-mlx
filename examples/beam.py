"""Compare uniform, tapered and null-steered 2D transmit beams."""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.signal.windows import taylor

array = runpy.run_path(str(Path(__file__).with_name("antenna.py")))
angles = array["THETA"]
steering = array["weights"]
TARGET, NULL = 20, -12
names = ("Uniform", "Taylor", "Taylor + null")


def drives(target=TARGET, null=NULL):
    """Remove the null-direction component and match summed squared currents."""
    u = steering(target)
    v = u * taylor(len(u), nbar=3, sll=30)
    n = steering(null)
    w = v - n * (np.vdot(n, v) / np.vdot(n, n))
    rows = np.stack([u, v, w])
    return rows * np.sqrt(len(u)) / np.linalg.norm(rows, axis=1, keepdims=True)


def simulate(ppw):
    basis = array["solve"](ppw).fields["Ez"]
    return array["far_field"](basis, ppw)


def patterns(far, currents):
    return np.array([array["power"](far @ w) for w in currents])


def db(p):
    return 10 * np.log10(np.maximum(p, 1e-16))


def render(out, far, rows):
    import matplotlib.pyplot as plt
    from PIL import Image

    fig = plt.figure(figsize=(11, 5.8), facecolor="#f6f9fc")
    ink, blue, orange = "#132d46", "#1769bd", "#c35422"
    fig.text(
        0.065,
        0.915,
        "2.45 GHz   /   EIGHT ELEMENTS    •    2D FDFD",
        color=blue,
        weight="bold",
    )
    fig.text(
        0.065, 0.825, "Shaping the transmit beam", fontsize=21, weight="bold", color=ink
    )
    title = fig.text(0.94, 0.83, "", ha="right", fontsize=15, color=blue, weight="bold")
    ax = fig.add_axes([0.08, 0.21, 0.55, 0.52])
    ax.set(
        xlim=(-90, 90),
        ylim=(-110, 3),
        xticks=np.arange(-90, 91, 30),
        xlabel="Angle from broadside (deg)",
        ylabel="Relative power (dB)",
    )
    ax.grid(color="#dce6ef")
    ax.axvline(NULL, color=orange, ls=":")
    ax.axvline(TARGET, color="#379884", ls=":")
    for w, label, color in zip(rows[:2], names[:2], ["#849cb1", "#379884"]):
        ax.plot(angles, db(array["power"](far @ w)), color=color, lw=1.4, label=label)
    (line,) = ax.plot(angles, angles, color=blue, lw=2.3, label="Current beam")
    ax.legend(loc="lower right", fontsize=9)
    (dot,) = ax.plot([], [], "o", color=orange)
    amps = fig.add_axes([0.715, 0.545, 0.23, 0.185])
    phase = fig.add_axes([0.715, 0.21, 0.23, 0.185])
    x = np.arange(1, 9)
    bars = amps.bar(x, np.ones(8), color=blue)
    amps.set(ylim=(0, 1.6), xticks=x, title="Current amplitude (a.u.)")
    (dots,) = phase.plot(x, x, "o", color=orange)
    phase.set(
        xlim=(0.5, 8.5),
        xticks=x,
        ylim=(-185, 185),
        yticks=[-180, 0, 180],
        xlabel="Element",
        title="Phase (deg)",
    )
    footer = fig.text(0.08, 0.06, "", weight="bold", color=ink, fontsize=12)
    frames = []
    for i in range(21):
        j = min(i // 10, 1)
        t = i / 10 - j
        w = (1 - t) * rows[j] + t * rows[j + 1]
        w *= np.sqrt(8) / np.linalg.norm(w)
        p = array["power"](far @ w)
        level = db(p[np.argmin(abs(angles - NULL))])
        title.set_text(names[i // 10] if i % 10 == 0 else f"{names[j + 1]}   {t:.0%}")
        line.set_ydata(db(p))
        dot.set_data([NULL], [level])
        for bar, h in zip(bars, abs(w)):
            bar.set_height(h)
        dots.set_ydata(np.angle(w, deg=True))
        footer.set_text(
            f"Target   +20°        |        Peak   {angles[p.argmax()]:.1f}°        |        Power at −12°   {level:.1f} dB"
        )
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        frames.append(frame.quantize(256))
    frame.save(out / "summary.png")
    frames[0].save(
        out / "beam.gif",
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=[1500 if i % 10 == 0 else 140 for i in range(21)],
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    rows = drives()
    coarse = patterns(simulate(16), rows)
    far = simulate(32)
    fine = patterns(far, rows)
    report = {}
    for name, p, q, w in zip(names, fine, coarse, rows):
        report[name] = {
            **array["metrics"](p),
            "minus12_db": float(db(p[np.argmin(abs(angles - NULL))])),
            "grid_delta": float(abs(p - q).max()),
            "amplitude": abs(w).tolist(),
            "phase_deg": np.angle(w, deg=True).tolist(),
        }
        print(name, list(report[name].values())[:5])
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savetxt(
        out / "patterns.csv",
        np.column_stack((angles, fine.T)),
        delimiter=",",
        header="deg,uniform,taylor,null",
        comments="",
    )
    render(out, far, rows)
    if (
        any(
            abs(r["peak_deg"] - TARGET) > 1 or r["grid_delta"] >= 0.05
            for r in report.values()
        )
        or report["Taylor"]["sidelobe_db"] >= -22
        or report[names[-1]]["minus12_db"] >= -40
    ):
        raise RuntimeError("Beam validation failed")


if __name__ == "__main__":
    main()
