"""Generate a self-contained pulse radar lab from TMz point-probe measurements."""

from __future__ import annotations

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import find_peaks, hilbert

from maxwell_mlx.core import (
    C0_SI,
    GaussianPulse,
    PointProbe2D,
    PointSource2D,
    YeeGrid2D,
)
from maxwell_mlx.core._tmz import step_tmz_cpml
from maxwell_mlx.core.cpml import _cpml_arrays

# c = 1, lengths in metres, simulation time in metres of light travel.
GRID = YeeGrid2D(361, 181, 0.02, npml_x=16, npml_y=16)
TX = (46, 90)
N = 1121
STRIDE = 8
RANGES = (2, 2.5, 3, 3.5, 4, 4.5, 5)
GAPS = (0.04, 0.24, 0.48, 0.96, 1.44)
WIDTHS = {"short": 0.24, "long": 0.60}
X = (np.arange(GRID.nx)[:, None] - TX[0]) * GRID.dx
Y = (np.arange(GRID.ny)[None, :] - TX[1]) * GRID.dx


def scene(shape="plate", distance=4, material="metal", gap=None):
    """For a tilted plate, distance denotes the centre of its front face. Pairs sit on opposite sides of the axis."""
    u = X - distance
    if gap is not None:
        mask = np.zeros((GRID.nx, GRID.ny), dtype=bool)
        for r, y in ((distance, 0.56), (distance + gap, -0.56)):
            x = np.sqrt((r + 0.16) ** 2 - y**2)
            mask |= (X - x) ** 2 + (Y - y) ** 2 <= 0.16**2 + 1e-10
    elif shape == "plate":
        mask = (u >= -1e-8) & (u < 0.16 - 1e-8) & (abs(Y) < 0.61)
    elif shape == "round":
        mask = (u - 0.6) ** 2 + Y**2 <= 0.6**2 + 1e-10
    elif shape == "tilt":
        # Rotate the same plate by 35 degrees about the centre of its front face.
        a = np.deg2rad(35)
        depth = u * np.cos(a) + Y * np.sin(a)
        mask = (depth >= -1e-8) & (depth < 0.16) & (abs(Y * np.cos(a) - u * np.sin(a)) <= 0.6)
    elif shape == "air":
        mask = np.zeros((GRID.nx, GRID.ny), dtype=bool)
    else:
        raise ValueError(shape)
    er, sigma = {"metal": (1.0, 1e5), "wood": (2.5, 0.45)}[material]
    return 1.0 + (er - 1.0) * mask, sigma * mask


def numpy_run(eps, sigma, src, probe, stride):
    """Small CPU reference for a single point current and co-located receiver."""
    g = GRID
    dt = g.dt
    interior = np.s_[1:-1, 1:-1]
    half = 0.5 * sigma[interior] * dt / eps[interior]
    ca = (1 - half) / (1 + half)
    cb = (dt / eps[interior]) / (1 + half)
    ez = np.zeros_like(eps)
    hx, hy = np.zeros_like(ez[:, :-1]), np.zeros_like(ez[:-1])
    state = (ez, hx, hy, hx.copy(), hy.copy(), np.zeros_like(ca), np.zeros_like(ca))
    cpml = _cpml_arrays(g)
    drive = src.waveform.sample((np.arange(N) + 0.5) * dt)
    trace, frames = np.empty(N), []
    for i, current in enumerate(drive):
        state = step_tmz_cpml(
            *state, ca, cb, dt, dt, **cpml, inv_dx=1 / g.dx, inv_dy=1 / g.dy, pad=np.pad
        )
        ez = state[0]
        ez[src.ix, src.iy] -= dt * current
        trace[i] = ez[probe.ix, probe.iy]
        if stride and i % stride == 0:
            frames.append(ez.copy())
    return trace, frames


def simulate(backend, width="short", stride=STRIDE, **target):
    pulse = GaussianPulse(f0=2.0, fwidth=1 / (np.pi * WIDTHS[width]))
    src = PointSource2D(*TX, pulse)
    probe = PointProbe2D("rx", *TX)
    eps, sigma = scene(**target)
    if backend == "numpy":
        trace, frames = numpy_run(eps, sigma, src, probe, stride)
    else:
        from maxwell_mlx._examples import time_domain

        run = time_domain(GRID, eps, [src], sigma=sigma, monitors=[probe], length_unit_m=1.).run(
            n_steps=N, snapshot_every=stride
        )
        trace, frames = run.monitors["rx"].values, list(run.snapshots)
    if not np.isfinite(trace).all():
        raise FloatingPointError("Nonfinite receiver trace")
    times = (np.arange(N) + 1) * GRID.dt - pulse.peak_time
    return times, trace, frames


def measure(times, echo):
    """Detect peaks of the analytic signal without consulting target positions."""
    env = np.abs(hilbert(echo, 2 * len(echo))[: len(echo)])
    gate = (times >= 2.0) & (times <= 11.6)
    peaks, _ = find_peaks(env, prominence=0.35 * env[gate].max(), distance=round(0.25 / GRID.dt))
    peaks = peaks[gate[peaks]]
    return env, peaks


def atlas(frames):
    """Signed Ez in one grayscale PNG, 10 frames per row on a fixed asinh scale."""
    tiles = []
    for field in frames:
        a = field[16:336:2, 20:160:2].T[::-1]
        z = np.arcsinh(a / 2.5e-5) / np.arcsinh(2.0e-4 / 2.5e-5)
        tiles.append((128 + 4 * np.rint(31 * np.clip(z, -1, 1))).astype("uint8"))
    tiles.extend([np.full_like(tiles[0], 128)] * (-len(tiles) % 10))
    pixels = np.stack(tiles).reshape(-1, 10, 70, 160).transpose(0, 2, 1, 3).reshape(-1, 1600)
    buf = BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def scenarios(width):
    if width == "short":
        for d in RANGES:
            yield f"r{d}", {"distance": d}
        yield "wood", {"material": "wood"}
        yield "round", {"shape": "round"}
        yield "tilt", {"shape": "tilt"}
    for gap in GAPS:
        yield f"{width}{gap}", {"distance": 3, "gap": gap}


def generate(backend):
    cases = {}
    for width in WIDTHS:
        times, air, _ = simulate(backend, width, None, shape="air")
        for key, cfg in scenarios(width):
            _, signal, frames = simulate(backend, width, **cfg)
            echo = signal - air
            env, peaks = measure(times, echo)
            if not len(peaks):
                raise ValueError(f"No detected echo in {key}")
            # Record actual mask boundaries for the overlay, including staircasing.
            mask = scene(**cfg)[1] > 0
            coords = np.argwhere(mask) - TX
            cases[key] = {
                "target": cfg,
                "width": width,
                "t0": times[0] * 1e9 / C0_SI,
                "peaks": peaks.tolist(),
                "signal": np.round(echo * 1e6, 3).tolist(),
                "env": np.round(env * 1e6, 3).tolist(),
                "mask": coords.tolist(),
                "image": atlas(frames),
            }
            print(
                key,
                "m",
                (times[peaks] / 2).round(3),
                "peak",
                (env[peaks] * 1e6).round(2),
                flush=True,
            )
            del frames
    return {
        "cases": cases,
        "backend": backend,
        "dt": GRID.dt * 1e9 / C0_SI,
        "stride": STRIDE,
        "gaps": GAPS,
        "ranges": RANGES,
        "c": C0_SI / 1e9,
        "dx": GRID.dx,
    }


def export(data, out):
    template = Path(__file__).with_name("radar.html").read_text(encoding="utf-8")
    page = template.replace(
        "__RADAR_DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False)
    )
    (out / "report.html").write_text(page, encoding="utf-8")
    summary = {}
    for key, case in data["cases"].items():
        times = [case["t0"] + i * data["dt"] for i in case["peaks"]]
        summary[key] = {
            "target": case["target"],
            "pulse": case["width"],
            "delay_ns": times,
            "range_m": [t * data["c"] / 2 for t in times],
            "peak_u": [case["env"][i] for i in case["peaks"]],
        }
    (out / "measurements.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--backend", choices=["mlx", "cpu", "numpy"], default="mlx")
    args = parser.parse_args()
    if args.backend == "cpu":
        import mlx.core as mx

        mx.set_default_device(mx.cpu)
    args.out.mkdir(parents=True, exist_ok=False)
    export(generate(args.backend), args.out)


if __name__ == "__main__":
    main()
