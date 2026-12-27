"""Centered scalar TMz wave equation with damping outside the displayed region."""

import json
import sys
from pathlib import Path

import numpy as np
from emc import geometry
from emc_inverse import error, scan
from scipy.ndimage import laplace


def pulse(p, design):
    dt = 0.65 / p
    mid = 7 * p
    a = np.maximum(abs(np.arange(-mid, mid + 1)) / p - 3, 0)
    damp = dt * 2 * ((a[:, None] / 4) ** 3 + (a[None, :] / 4) ** 3)
    mask = np.pad(geometry(p, design), 3 * p)
    mask[[0, -1]] = True
    mask[:, [0, -1]] = True
    old = np.zeros_like(damp)
    e = old.copy()
    frames = []
    source = 0j
    field = np.zeros_like(e, dtype=complex)
    for n in range(1600 if design is None else 685):
        t = n * dt
        drive = np.cos(np.pi * 0.5 * (t - 12)) * np.exp(-0.5 * ((t - 12) / 2) ** 2)
        if design is None:
            phase = np.exp(-0.5j * np.pi * t)
            source += phase * drive
            field += phase * e
        if n % 4 == 0 and 160 <= n <= 684:
            frames.append(e[mid - 50 : mid + 51, mid - 50 : mid + 51].copy())
        new = (2 * e - (1 - damp) * old + 0.65**2 * laplace(e)) / (1 + damp)
        new[mid, mid] += 0.65**2 * drive
        new[mask] = 0
        old, e = e, new
    return np.array(frames), field[
        3 * p : -3 * p, 3 * p : -3 * p
    ] / source if design is None else None


def run(out):
    p = 20
    rows = json.loads((out / "shield.json").read_text())
    best = tuple(rows[-1][2])
    frames = []
    for d in (None, (1, 0), best):
        data, field = pulse(p, d)
        frames.append(data)
        if d is None:
            free = np.load(out / "free-20-0.25.npy")
            err = error(scan(field, p, 0.8, 0.25)[0], scan(free, p, 0.8, 0.25)[0])
            print(err, flush=True)
            np.save(out / "td.npy", field)
    np.savez(
        out / "pulse.npz",
        frames=frames,
        time=np.arange(160, 685, 4) * 0.65 / p,
        err=err,
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
