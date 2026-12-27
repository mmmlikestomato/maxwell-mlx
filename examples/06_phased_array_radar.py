"""Simulate a steered pulsed-array radar and retain coherent receiver traces."""

from __future__ import annotations

import argparse
import base64
import json
import math
import time
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import hilbert

from maxwell_mlx.core import C0_SI, GaussianPulse, YeeGrid2D
from maxwell_mlx.core._tmz import step_tmz_cpml
from maxwell_mlx.core.cpml import _cpml_arrays

# 15 x 10.8 m domain, 1.5 cm cells, 10 cells/wavelength at 2 GHz.
GRID = YeeGrid2D(1001, 721, 0.015, courant=0.95, npml_x=18, npml_y=18)
F0_HZ, BANDWIDTH_HZ = 2e9, 0.6e9
F0, FWIDTH = F0_HZ / C0_SI, BANDWIDTH_HZ / C0_SI
PULSE = GaussianPulse(f0=F0, fwidth=FWIDTH)
ARRAY_X = 1.8
N_ELEMENTS, ELEMENT_PITCH = 16, 0.06
ELEMENT_OFFSETS = (np.arange(N_ELEMENTS) - (N_ELEMENTS - 1) / 2) * ELEMENT_PITCH
ELEMENT_Y = ELEMENT_OFFSETS.copy()
TX_IX = round(ARRAY_X / GRID.dx)
ELEMENT_IY = np.rint(ELEMENT_Y / GRID.dy + GRID.ny // 2).astype(int)
ARRAY_WINDOW = np.hanning(N_ELEMENTS).astype(np.float32)
ANGLES_DEG = np.arange(-36.0, 36.001, 4.0)
RANGES_M = np.arange(4.0, 8.501, 0.05)
MAX_RANGE = 8.5
N_STEPS = math.ceil((2 * MAX_RANGE + PULSE.peak_time + 4 * PULSE.tau) / GRID.dt)
TARGETS = (
    {"id": "A", "range_m": 5.8, "angle_deg": -20.0, "radius_m": 0.22},
    {"id": "B", "range_m": 6.6, "angle_deg": 4.0, "radius_m": 0.20},
    {"id": "C", "range_m": 7.5, "angle_deg": 24.0, "radius_m": 0.23},
)
TARGET_CONDUCTIVITY = 5_000.0
CPML = _cpml_arrays(GRID)
X = np.arange(GRID.nx, dtype=np.float32)[:, None] * GRID.dx
Y = (np.arange(GRID.ny, dtype=np.float32)[None, :] - GRID.ny // 2) * GRID.dy


def material_map():
    """Three conducting circular targets at different polar locations."""
    eps = np.ones((GRID.nx, GRID.ny), dtype=np.float32)
    sigma = np.zeros_like(eps)
    for target in TARGETS:
        theta = np.deg2rad(target["angle_deg"])
        cx = ARRAY_X + target["range_m"] * np.cos(theta)
        cy = target["range_m"] * np.sin(theta)
        mask = (X - cx) ** 2 + (Y - cy) ** 2 <= target["radius_m"] ** 2
        sigma[mask] = TARGET_CONDUCTIVITY
    return eps, sigma


def focus_delays(angle_deg: float) -> np.ndarray:
    """Zero-mean true-time steering delays, focused at the maximum range."""
    theta = np.deg2rad(angle_deg)
    fx = ARRAY_X + MAX_RANGE * np.cos(theta)
    fy = MAX_RANGE * np.sin(theta)
    distance = np.hypot(fx - ARRAY_X, fy - ELEMENT_Y)
    return distance.mean() - distance


def numpy_run(
    angle_deg: float, eps: np.ndarray, sigma: np.ndarray, capture_frames: bool = False
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Mixed-precision TMz+CPML solver sharing the package's exact Yee step equations."""
    g, dt = GRID, GRID.dt
    inside = np.s_[1:-1, 1:-1]
    half = 0.5 * sigma[inside] * dt / eps[inside]
    ca = (1 - half) / (1 + half)
    cb = (dt / eps[inside]) / (1 + half)
    ez = np.zeros((g.nx, g.ny), dtype=np.float32)
    hx = np.zeros((g.nx, g.ny - 1), dtype=np.float32)
    hy = np.zeros((g.nx - 1, g.ny), dtype=np.float32)
    state = (ez, hx, hy, hx.copy(), hy.copy(), np.zeros_like(ca), np.zeros_like(ca))
    delays = focus_delays(angle_deg)
    t_sample = (np.arange(N_STEPS, dtype=np.float64) + 0.5) * dt
    drives = np.stack([PULSE.sample(t_sample - delay) for delay in delays]).astype(np.float32)
    traces = np.empty((N_STEPS, N_ELEMENTS), dtype=np.float32)
    frames = []
    for step in range(N_STEPS):
        state = step_tmz_cpml(
            *state, ca, cb, dt, dt, **CPML, inv_dx=1 / g.dx, inv_dy=1 / g.dy, pad=np.pad
        )
        ez = state[0]
        ez[TX_IX, ELEMENT_IY] -= dt * drives[:, step] * ARRAY_WINDOW
        traces[step] = ez[TX_IX, ELEMENT_IY]
        if capture_frames and step % 32 == 0:
            frames.append(ez[::2, ::2].astype(np.float16))
    return traces, frames


def transmit_sources(angle_deg: float):
    from maxwell_mlx.core import PointSource2D

    # Match the transmit taper and steering delays used in numpy_run.
    return [
        PointSource2D(
            TX_IX,
            int(j),
            replace(
                PULSE, t0=PULSE.peak_time + float(delay), amplitude=PULSE.amplitude * float(weight)
            ),
        )
        for j, delay, weight in zip(ELEMENT_IY, focus_delays(angle_deg), ARRAY_WINDOW)
    ]


def mlx_run(
    angle_deg: float, eps: np.ndarray, sigma: np.ndarray, capture_frames: bool = False
) -> tuple[np.ndarray, list[np.ndarray]]:
    from maxwell_mlx._examples import time_domain
    from maxwell_mlx.core import PointProbe2D

    sources = transmit_sources(angle_deg)
    probes = [PointProbe2D(f"rx{i}", TX_IX, int(j)) for i, j in enumerate(ELEMENT_IY)]
    result = time_domain(
        GRID, eps, sources, sigma=sigma, monitors=probes, length_unit_m=1.
    ).run(n_steps=N_STEPS, snapshot_every=32 if capture_frames else None)
    traces = np.stack([result.monitors[p.name].values for p in probes], axis=1)
    return traces.astype(np.float32), [a[::2, ::2].astype(np.float16) for a in result.snapshots]


def simulate_angle(backend: str, angle_deg: float, capture_frames: bool = False):
    eps, sigma = material_map()
    if backend == "numpy":
        return numpy_run(angle_deg, eps, sigma, capture_frames)
    if backend in ("mlx", "cpu"):
        import mlx.core as mx

        if backend == "cpu":
            mx.set_default_device(mx.cpu)
        return mlx_run(angle_deg, eps, sigma, capture_frames)
    raise ValueError(f"Unknown backend: {backend}")


def beamform_map(traces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matched-filter and delay-and-sum scan for the recorded steering angles."""
    if traces.shape != (len(ANGLES_DEG), N_STEPS, N_ELEMENTS):
        raise ValueError("traces must have shape (scan angles, time samples, array elements)")
    times = (np.arange(N_STEPS) + 1) * GRID.dt
    analytic = hilbert(traces.astype(np.float64), axis=1)
    offsets = np.arange(-3 * PULSE.tau, 3 * PULSE.tau + 0.5 * GRID.dt, GRID.dt)
    template = np.exp(-0.5 * (offsets / PULSE.tau) ** 2) * np.exp(2j * np.pi * F0 * offsets)
    norm = float(np.sum(np.abs(template) ** 2))
    energy = np.zeros((len(ANGLES_DEG), len(RANGES_M)), dtype=np.float32)
    for ia, angle in enumerate(ANGLES_DEG):
        theta = np.deg2rad(angle)
        for ir, rng in enumerate(RANGES_M):
            px = ARRAY_X + rng * np.cos(theta)
            py = rng * np.sin(theta)
            receive = np.hypot(px - ARRAY_X, py - ELEMENT_Y)
            center = PULSE.peak_time + rng + receive + 0.5 * GRID.dt
            aligned = np.empty((N_ELEMENTS, len(offsets)), dtype=np.complex128)
            for el in range(N_ELEMENTS):
                aligned[el] = np.interp(
                    center[el] + offsets, times, analytic[ia, :, el].real
                ) + 1j * np.interp(center[el] + offsets, times, analytic[ia, :, el].imag)
            combined = np.sum(aligned * ARRAY_WINDOW[:, None], axis=0) / ARRAY_WINDOW.sum()
            value = np.sum(np.conj(template) * combined) / norm
            energy[ia, ir] = abs(value)
    db = 20 * np.log10(np.maximum(energy / energy.max(), 1e-8))
    peaks = np.argwhere(
        (energy == maximum_filter(energy, size=(3, 5), mode="nearest")) & (db > -22)
    )
    peaks = sorted(peaks, key=lambda p: energy[tuple(p)], reverse=True)
    kept = []
    for ia, ir in peaks:
        if all(abs(ia - ja) >= 2 or abs(ir - jr) >= 4 for ja, jr in kept):
            kept.append((int(ia), int(ir)))
    detections = [
        {
            "angle_deg": float(ANGLES_DEG[ia]),
            "range_m": float(RANGES_M[ir]),
            "relative_db": float(db[ia, ir]),
            "amplitude": float(energy[ia, ir]),
        }
        for ia, ir in kept[:8]
    ]
    return energy, db, np.asarray(detections, dtype=object)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mlx", "cpu", "numpy"), default="mlx")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run only the broadside scan for a quick numerical check",
    )
    parser.add_argument("--out", type=Path, default=Path("benchmarks/phased_array_radar.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out.with_suffix(".traces.npz")
    frame_path = args.out.parent / "phased_array_field_frames.npz"
    angles = np.array([0.0]) if args.smoke else ANGLES_DEG
    traces_by_angle = {}
    if checkpoint.exists() and not args.smoke:
        with np.load(checkpoint) as saved:
            if "backend" in saved and saved["backend"].item() == args.backend:
                for angle in angles:
                    key = f"a{angle:+05.1f}"
                    if key in saved and (angle != 0 or frame_path.exists()):
                        traces_by_angle[key] = saved[key]
    start = time.perf_counter()
    for i, angle in enumerate(angles):
        key = f"a{angle:+05.1f}"
        if key in traces_by_angle:
            continue
        one = time.perf_counter()
        frames_angle = abs(float(angle)) < 0.1
        traces, frames = simulate_angle(args.backend, float(angle), capture_frames=frames_angle)
        traces_by_angle[key] = traces
        if not args.smoke:
            np.savez_compressed(checkpoint, backend=np.array(args.backend), **traces_by_angle)
        elapsed = time.perf_counter() - one
        done = len(traces_by_angle)
        remaining = (len(angles) - done) * elapsed
        print(
            f"{i + 1:02d}/{len(angles)}  steer {angle:+5.1f}°  "
            f"{elapsed:.1f}s  ETA {remaining / 60:.1f} min",
            flush=True,
        )
        if frames_angle and not args.smoke:
            np.savez_compressed(
                frame_path,
                frames=np.stack(frames),
                angle_deg=angle,
                dt_seconds=GRID.dt / C0_SI,
                dx_m=GRID.dx,
            )
    if args.smoke:
        traces = np.asarray([traces_by_angle[f"a{angles[0]:+05.1f}"]])
        print(
            "trace",
            traces.shape,
            "peak",
            float(np.max(np.abs(traces))),
            "finite",
            bool(np.isfinite(traces).all()),
        )
        return
    all_traces = np.stack([traces_by_angle[f"a{a:+05.1f}"] for a in angles])
    energy, db, detections = beamform_map(all_traces)
    packed = zlib.compress(all_traces.astype("<f4").tobytes(), level=6)
    payload = {
        "metadata": {
            "backend": args.backend,
            "grid": [GRID.nx, GRID.ny],
            "dx_m": GRID.dx,
            "courant": GRID.courant,
            "n_steps": N_STEPS,
            "dt_ns": GRID.dt / C0_SI * 1e9,
            "frequency_GHz": F0_HZ / 1e9,
            "bandwidth_GHz": BANDWIDTH_HZ / 1e9,
            "elements": N_ELEMENTS,
            "element_pitch_m": ELEMENT_PITCH,
            "pulse_sigma_ns": PULSE.tau / C0_SI * 1e9,
            "focus_range_m": MAX_RANGE,
            "trace_shape": list(all_traces.shape),
            "trace_encoding": "base64(zlib(float32 little-endian))",
            "runtime_seconds": round(time.perf_counter() - start, 3),
        },
        "scan_angles_deg": angles.tolist(),
        "range_bins_m": RANGES_M.tolist(),
        "targets": list(TARGETS),
        "detections": detections.tolist(),
        "energy": np.round(energy, 9).tolist(),
        "relative_db": np.round(db, 2).tolist(),
        "receiver_traces_zlib_base64": base64.b64encode(packed).decode("ascii"),
    }
    args.out.write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )
    print("detections", detections.tolist(), flush=True)
    print("saved", args.out, "elapsed", payload["metadata"]["runtime_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
