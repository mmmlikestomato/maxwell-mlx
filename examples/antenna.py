"""Steer eight TMz line currents in front of an infinite PEC reflector."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from maxwell_mlx.core import C0_SI
from maxwell_mlx.simulation import RHS, Boundary, Grid, Simulation

HZ = 2.45e9
WAVELENGTH = C0_SI / HZ
Y = (np.arange(8) - 3.5) / 2  # Positions in wavelengths
THETA = np.linspace(-90, 90, 1801)
CASES = (-30, 0, 30)


def weights(steer):
    """Negative phase progression for positive y steering with exp(+i wt)."""
    return np.exp(-2j * np.pi * Y * np.sin(np.deg2rad(steer)))


def power(amplitude):
    p = np.abs(amplitude) ** 2
    if not np.isfinite(p).all() or p.max() <= 0:
        raise ValueError("Expected finite nonzero radiation")
    return p / p.max()


def reference(steer):
    """Continuous-space array factor times the quarter-wave image factor."""
    angle = np.deg2rad(THETA)
    u = 0.5 * (np.sin(angle) - np.sin(np.deg2rad(steer)))
    return power(np.sinc(len(Y) * u) / np.sinc(u) * np.sin(np.pi / 2 * np.cos(angle)))


def metrics(p):
    """Interpolate half-power crossings and exclude the lobe between first minima."""
    i = int(p.argmax())
    left = np.flatnonzero(p[:i] < 0.5)[-1]
    right = i + np.flatnonzero(p[i:] < 0.5)[0]
    a = np.interp(0.5, p[[left, left + 1]], THETA[[left, left + 1]])
    b = np.interp(0.5, p[[right, right - 1]], THETA[[right, right - 1]])
    nulls = find_peaks(-p)[0]
    lo, hi = nulls[nulls < i][-1], nulls[nulls > i][0]
    side = max(p[:lo].max(), p[hi + 1 :].max())
    return {
        "peak_deg": float(THETA[i]),
        "hpbw_deg": float(b - a),
        "sidelobe_db": float(10 * np.log10(side)),
    }


def solve(ppw, positions=Y):
    """Compute all element fields at once. One length unit equals a wavelength."""
    if ppw < 8 or ppw % 4:
        raise ValueError("Use a multiple of four cells per wavelength, at least eight")
    mid = 5 * ppw
    n = 2 * mid + 1
    rhs = np.zeros((n, n, len(Y)), complex)
    ticks = np.asarray(positions) * ppw
    if (
        ticks.shape != Y.shape
        or not np.allclose(ticks, np.rint(ticks), rtol=0, atol=1e-9)
        or np.max(abs(ticks)) >= 3 * ppw
        or np.any(np.diff(ticks) <= 0)
    ):
        raise ValueError("Expected ordered on-grid positions inside the contour")
    j = mid + np.rint(ticks).astype(int)
    for sign in (1, -1):
        rhs[mid + sign * (ppw // 4), j, np.arange(len(Y))] = sign * ppw**2
    sim = Simulation(
        grid=Grid(n, n, 1 / ppw, length_unit_m=WAVELENGTH),
        solver="fdfd",
        boundary=Boundary("pml", ppw, ppw),
        sources=(RHS(rhs.reshape(n * n, -1)),),
    )
    return sim.run(frequency=1.0)


def far_field(ez, ppw):
    """2D Green identity on a rectangle around sources and images.

    Use exp(+i k r.hat) as a test wave for outgoing exp(-i k r) fields.
    The omitted common factor cancels in normalized power.
    """
    mid = ez.shape[0] // 2
    theta = np.deg2rad(THETA)
    k = 2 * np.pi * np.array([np.cos(theta), np.sin(theta)])
    far = np.zeros((len(theta), len(Y)), complex)
    for axis, radius, span in ((0, ppw, 3 * ppw), (1, 3 * ppw, ppw)):
        field = np.moveaxis(ez, axis, 0)
        t = np.arange(-span, span + 1)
        for sign in (-1, 1):
            i, j = mid + sign * radius, mid + t
            normal = sign * (field[i + 1, j] - field[i - 1, j]) * ppw / 2
            phase = np.exp(
                1j * (k[axis, :, None] * sign * radius + k[1 - axis, :, None] * t) / ppw
            )
            phase[:, [0, -1]] *= 0.5  # Trapezoidal quadrature on each edge
            far += (
                phase @ normal - 1j * sign * k[axis, :, None] * (phase @ field[i, j])
            ) / ppw
    return far


def evaluate(folder):
    import scipy

    from maxwell_mlx import io

    rows = []
    coarse = {}
    columns = {"theta_deg": THETA}
    for ppw in (16, 32):
        result = solve(ppw)
        io.save(result, folder / f"grid{ppw}")
        ez = result.fields["Ez"]
        far = far_field(ez, ppw)
        for steer in CASES:
            w = weights(steer)
            field = ez @ w
            p = power(far @ w)
            columns[f"grid{ppw}_{steer}"] = p
            if ppw == 16:
                coarse[steer] = p
                continue
            target = reference(steer)
            columns[f"reference_{steer}"] = target
            model, exact = metrics(p), metrics(target)
            rows.append(
                {
                    "steer_deg": steer,
                    "fdfd": model,
                    "reference": exact,
                    "max_power_error": float(np.max(abs(p - target))),
                    "grid_delta": float(np.max(abs(p - coarse[steer]))),
                    "pec_residual": float(abs(field[5 * ppw]).max() / abs(field).max()),
                }
            )
    np.savetxt(
        folder / "patterns.csv",
        np.column_stack(list(columns.values())),
        header=",".join(columns),
        comments="",
        delimiter=",",
        fmt="%.10g",
    )
    report = {
        "frequency_hz": HZ,
        "wavelength_m": WAVELENGTH,
        "backend": result.metadata["backend"],
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "cases": rows,
    }
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    for row in rows:
        model, exact = row["fdfd"], row["reference"]
        if (
            abs(model["peak_deg"] - exact["peak_deg"]) > 0.5
            or abs(model["hpbw_deg"] - exact["hpbw_deg"]) > 1
            or row["max_power_error"] > 0.05
            or row["grid_delta"] > 0.08
            or row["pec_residual"] >= 1e-8
        ):
            raise RuntimeError(f"Validation failed for {row['steer_deg']} degrees")


def render(result, folder):
    """Animate steady states with a fixed scale across the entire sweep."""
    import matplotlib.pyplot as plt
    from PIL import Image

    ppw = 32
    mid = 5 * ppw
    basis = result.fields["Ez"]
    far = far_field(basis, ppw)
    # Crop out PML and the unphysical image half-plane.
    xy = basis[mid : mid + 4 * ppw + 1, 2 * ppw : 8 * ppw + 1]
    sweep = list(range(-30, 31, 2))
    fields = [np.abs(xy @ weights(s)) for s in sweep]
    scale = np.max(fields)
    ink, blue, orange = "#132d46", "#1769bd", "#c35422"
    fig = plt.figure(figsize=(12, 6.75), dpi=100, facecolor="#f6f9fc")
    fig.text(
        0.06,
        0.924,
        "MAXWELL  /  MLX     •     2D ELECTROMAGNETICS     /     TMz",
        color=blue,
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.06,
        0.844,
        "Steering an eight-element antenna",
        weight="bold",
        fontsize=22,
        color=ink,
    )
    fig.text(
        0.94,
        0.925,
        "2.45 GHz    /    FDFD",
        ha="right",
        color=blue,
        weight="bold",
        fontsize=11,
    )
    header = fig.text(
        0.94, 0.848, "", ha="right", fontsize=16, color=blue, weight="bold"
    )
    ax = fig.add_axes([0.075, 0.167, 0.235, 0.61])
    chart = fig.add_axes([0.477, 0.302, 0.46, 0.45])
    for panel in (ax, chart):
        panel.tick_params(colors=ink)
        for edge in panel.spines.values():
            edge.set_color("#acbfcc")
    mm = WAVELENGTH * 1000
    half = 0.5 / ppw
    img = ax.imshow(
        np.zeros(xy.shape[:2][::-1]),
        origin="lower",
        interpolation="bilinear",
        extent=np.array([-half, 4 + half, -3 - half, 3 + half]) * mm,
        cmap="viridis",
        vmin=-36,
        vmax=0,
    )
    ax.set(xlabel="x  (mm)", ylabel="y  (mm)")
    ax.axvline(0, lw=4, color=ink)
    ax.scatter(np.full(8, mm / 4), mm * Y, facecolor="white", edgecolor=ink, s=33)
    bar = fig.colorbar(
        img, cax=fig.add_axes([0.326, 0.167, 0.012, 0.61]), ticks=np.arange(-36, 1, 6)
    )
    bar.set_label(r"$|E_z|$   /   dB re sweep maximum", color=ink)
    chart.set(
        xlim=(-90, 90),
        ylim=(-40, 1),
        xticks=np.arange(-90, 91, 30),
        xlabel="Angle from +x toward +y  (degrees)",
        ylabel="Relative power  (dB)",
    )
    chart.set_title("Far-field pattern", loc="left", weight="bold", color=ink, pad=12)
    chart.grid(color="#dce6ef")
    chart.axhline(-10 * np.log10(2), ls=":", lw=1, color="#718598")
    (curve,) = chart.plot(THETA, np.zeros_like(THETA), color=blue, lw=2.3, label="FDFD")
    (dots,) = chart.plot(
        THETA[::30],
        np.zeros_like(THETA[::30]),
        "o",
        ms=4.5,
        mfc="white",
        mec=orange,
        label="Analytic",
    )
    chart.legend(
        loc="lower center", ncol=2, bbox_to_anchor=(0.75, 1.005), frameon=False
    )
    labels = []
    for x, name in zip(
        (0.477, 0.635, 0.817), ("PEAK ANGLE", "HALF-POWER WIDTH", "SIDELOBE")
    ):
        fig.text(x, 0.161, name, color="#486580", fontsize=9, weight="bold")
        labels.append(fig.text(x, 0.105, "", color=ink, fontsize=17, weight="bold"))
    fig.text(
        0.06,
        0.042,
        "Infinite PEC at x = 0    /    White dots mark line currents    /    "
        "61.18 mm spacing    /    Each pattern normalized to its peak",
        color="#486580",
        fontsize=10,
    )
    frames = []
    for steer, magnitude in zip(sweep, fields):
        w = weights(steer)
        p = power(far @ w)
        model = metrics(p)
        header.set_text(f"Steering   {steer:+d}°" if steer else "Steering   0°")
        img.set_data(20 * np.log10(np.maximum(magnitude.T / scale, 1e-5)))
        curve.set_ydata(10 * np.log10(np.maximum(1e-8, p)))
        dots.set_ydata(10 * np.log10(np.maximum(1e-8, reference(steer)[::30])))
        labels[0].set_text(f"{model['peak_deg']:.1f}°")
        labels[1].set_text(f"{model['hpbw_deg']:.2f}°")
        labels[2].set_text(f"{model['sidelobe_db']:.2f} dB")
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        if steer == 30:
            frame.save(folder / "summary.png")
        frames.append(frame.quantize(colors=256, dither=Image.Dither.NONE))
    plt.close(fig)
    cycle = frames + frames[-2:0:-1]
    delay = [500 if i in (0, 15, 30, 45) else 100 for i in range(len(cycle))]
    cycle[0].save(
        folder / "scan.gif",
        save_all=True,
        append_images=cycle[1:],
        duration=delay,
        loop=0,
        optimize=False,
    )


def main():
    from maxwell_mlx import io

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New output directory")
    parser.add_argument(
        "--replay", type=Path, help="Previous run directory for plotting only"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.replay is None:
        evaluate(args.out)
    render(io.load((args.replay or args.out) / "grid32"), args.out)


if __name__ == "__main__":
    main()
