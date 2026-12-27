"""Fixed-geometry component refinement on three grids."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from calibrate import ARCHIVE, BIAS, SHA, arm, frozen, symmetric
from network import guide, mode
from phase_check import NM, complex_array, half_splitter, pairs
from scipy.optimize import brentq

CASES = ((0, 1500), (0, 1550), (1, 1550))


def bends(out):
    x, delays = frozen()
    for i, nm in CASES:
        for j, delay in enumerate(delays):
            path = out / f"10-{j}-{i}-{nm}.npy"
            values = arm(x[0], delay, BIAS[i], nm / 1000, 0.01)
            np.save(path, values)
            print(path, values, flush=True)


def slab_beta(width, w):
    """Continuous symmetric slab, even TMz fundamental (Ez tangential)."""
    k = 2 * np.pi / w
    v = k * width * np.sqrt(7) / 2
    u = brentq(lambda z: z - v * np.cos(z), 0, min(v, np.pi / 2))
    return np.sqrt(8 * k * k - (2 * u / width) ** 2)


def straight(width, w, dx):
    nx, ny = round(8.4 / dx), round(6.4 / dx)
    y = (np.arange(ny) + 0.5 - ny / 2) * dx
    q, u = mode(y, width, w, dx)
    eps = np.broadcast_to(guide(y, width, dx), (nx, ny))
    r, t = symmetric(eps, [(q, u)], w, dx)
    ref = np.exp(-1j * q * (nx - 1 - 2 * round(2.64 / dx)))
    return np.array([q / dx, r.item(), t.item(), ref])


def components(out):
    x, _ = frozen()
    for i, nm in CASES:
        b = BIAS[i]
        for h in (40, 20, 10):
            path = out / f"straight-{h}-{i}-{nm}.npy"
            values = straight(x[0] + 2 * b, nm / 1000, h / 1000)
            np.save(path, values)
            print(path, values, flush=True)
        s = half_splitter(x, b, nm / 1000, 0.01)
        np.save(out / f"split-{i}-{nm}.npy", s)
        print(i, nm, abs(s[:, 0]) ** 2, flush=True)


def phase_delta(first, second):
    return abs(np.angle(second / first))


def phase_limits(split, relative):
    """Single-pass per-port extrema for arbitrary phase, fixed arm amplitudes."""
    transmission = split[2:, :2]
    lower, upper = abs(transmission * transmission[:, 0]).T
    upper = upper * abs(relative)
    return (lower - upper) ** 2, (lower + upper) ** 2


def compare(a, b, delay):
    p, q = complex_array(a["split"]), complex_array(b["split"])
    x, y = complex_array(a["arm"]), complex_array(b["arm"])
    changes = {
        "straight_rad": abs(a["beta"] - b["beta"]) * delay,
        "arm_rad": phase_delta(x[1] / x[2], y[1] / y[2]),
        "split_rad": phase_delta(p[3, 0] / p[2, 0], q[3, 0] / q[2, 0]),
        "split_power": abs(abs(p) ** 2 - abs(q) ** 2).max(),
        "arm_power": abs(abs(x[:2]) ** 2 - abs(y[:2]) ** 2).max(),
    }
    changes["stable"] = (
        all(
            bool(v < (0.01 if k.endswith("rad") else 0.005)) for k, v in changes.items()
        )
        and max(a["straight_error"], b["straight_error"]) < 1e-4
    )
    return changes


def summarize(out):
    x, delays = frozen()
    archive = json.loads((ARCHIVE.parent / "63_grid_data/results.json").read_text())
    assert archive["geometry_sha256"] == SHA
    rows = []
    for i, nm in CASES:
        k = NM.index(nm)
        beta0 = slab_beta(x[0] + 2 * BIAS[i], nm / 1000)
        for j, delay in enumerate(delays):
            name = ("original", "adjusted")[j]
            levels = []
            for h in (40, 20, 10):
                beta, r, t, ref = np.load(out / f"straight-{h}-{i}-{nm}.npy")
                if h == 10:
                    s = np.load(out / f"split-{i}-{nm}.npy")
                    raw = np.load(out / f"10-{j}-{i}-{nm}.npy")
                else:
                    s = complex_array(archive["splitters"][str(h)])[i, k]
                    raw = complex_array(archive[name][str(h)]["arm"])[i, k]
                np.testing.assert_allclose(
                    raw[3], np.exp(-1j * beta * delay), atol=1e-7, rtol=0
                )
                relative = raw[1] / raw[2]
                powers = abs(s[2:, 0]) ** 2
                minimum, maximum = phase_limits(s, relative)
                levels.append(
                    {
                        "grid_nm": h,
                        "single_pass_min": minimum.tolist(),
                        "single_pass_max": maximum.tolist(),
                        "beta": beta.real,
                        "straight": pairs(np.array([r, t, ref])),
                        "straight_error": max(abs(r), abs(t - ref)),
                        "split": pairs(s),
                        "arm": pairs(raw),
                        "split_powers": powers.tolist(),
                        "imbalance": abs(powers[0] / powers.sum() - 0.5),
                        "arm_phase": np.angle(relative),
                        "residual": np.angle(relative / raw[3]),
                        "arm_transmission": abs(raw[1]) ** 2,
                    }
                )
            steps = [compare(a, b, delay) for a, b in itertools.pairwise(levels)]
            rows.append(
                {
                    "name": name,
                    "delay_um": delay,
                    "bias_um": BIAS[i],
                    "wave_nm": nm,
                    "beta_continuum": beta0,
                    "levels": levels,
                    "steps": steps,
                }
            )
            print(name, i, nm, steps)
    result = {
        "sha256": SHA,
        "rows": rows,
        "stable": all(row["steps"][-1]["stable"] for row in rows),
    }
    (out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    action = {"--components": components, "--summary": summarize, "--bends": bends}
    action[sys.argv[2] if len(sys.argv) > 2 else "--bends"](Path(sys.argv[1]))
