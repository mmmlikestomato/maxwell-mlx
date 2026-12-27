"""Cross-check bent-arm phase estimates against frozen complete MZI devices."""

import json
import sys
from pathlib import Path

import numpy as np
from calibrate import ARCHIVE, BIAS, SHA, frozen, symmetric
from network import guide, join, mode

NM = (1495, 1500, 1505, 1545, 1550, 1555)
CENTER = np.array([1, 4])
HELD = np.array([0, 2, 3, 5])


def complex_array(pairs):
    a = np.asarray(pairs)
    return a[..., 0] + 1j * a[..., 1]


def pairs(a):
    return np.stack((a.real, a.imag), axis=-1).tolist()


def unpack(data, folder, i, key):
    a = complex_array(data[f"{folder}/center-{i}"][key])
    b = complex_array(data[f"{folder}/holdout-{i}"][key])
    if key == "split":
        a, b = a[1:3], b[2:6]
    return np.stack((b[0], a[0], b[1], b[2], a[1], b[3]))


def half_splitter(x, b, w, dx=0.02):
    """Same geometry as network.stage with even x count."""
    width, gap, length = x
    nx = round((length + 14.4) / dx)
    z = (np.arange(nx) + 0.5 - nx / 2) * dx
    ny = round(6.4 / dx)
    y = (np.arange(ny) + 0.5 - ny / 2) * dx
    ramp = np.clip((abs(z) - length / 2) / 4, 0, 1)
    pitch = width + gap + (1.6 - width - gap) * np.sin(np.pi * ramp / 2) ** 2
    eps = guide(abs(y)[None, :] - pitch[:, None] / 2, width + 2 * b, dx)
    ports = [mode(y - center, width + 2 * b, w, dx) for center in (-0.8, 0.8)]
    r, t = symmetric(eps, ports, w, dx)
    return np.block([[r, t], [t, r]])


def splitters(out):
    x, _ = frozen()
    old = json.loads((ARCHIVE / "scattering.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    for i, b in enumerate(BIAS):
        matrices = unpack(old, "mzi", i, "split")
        np.save(out / f"40-{i}.npy", matrices)
        fine = np.array([half_splitter(x, b, nm / 1000) for nm in NM])
        ref = complex_array(old[f"fine/center-{i}"]["split"])[1:3]
        np.testing.assert_allclose(fine[CENTER], ref, rtol=0, atol=1e-8)
        np.save(out / f"20-{i}.npy", fine)
        print(i, abs(fine[CENTER] - ref).max(), flush=True)


def network_power(split, q, dx, ratio, reflection=0j):
    """Reconnect splitters at their own reference planes.

    Each block has d µm of straight guide between its reference plane and
    its active region. Joining two blocks removes 2d from the arm length.
    For the isolated reflection de-embed 2d each way as well.
    """
    d = 3.2 - (round(2.64 / dx) + 0.5) * dx
    straight = np.exp(-1j * q * (30 - 2 * d) / dx)
    t = np.diag([straight, straight * ratio])
    r = np.diag([0j, reflection * np.exp(4j * q * d / dx)])
    arms = np.block([[r, t], [t, r]])
    s = join(join(split, arms, 2), split, 2)
    return abs(s[2:, 0]) ** 2


def factors(residuals):
    """Nearest-center, unit-modulus correction. Never use a held-out value."""
    c = residuals[..., CENTER]
    if not np.all(np.isfinite(c)) or (abs(c) < 1e-12).any():
        raise ValueError("unreliable center transmission")
    return np.repeat(c / abs(c), 3, axis=-1)


def errors(a):
    return {"max": float(abs(a).max()), "mean": float(abs(a).mean())}


def performance(p):
    rows = {}
    for name, ids in (("center", CENTER), ("holdout", HELD)):
        target = np.array([p[:, i, i // 3] for i in ids])
        leak = np.array([p[:, i, 1 - i // 3] for i in ids])
        rows[name] = {
            "minimum": float(target.min()),
            "leak": float(leak.max()),
            "passed": bool(target.min() > 0.85 and leak.max() < 0.01),
        }
    return rows


def branch(data, root, x, j, nm, coarse=None):
    dx = nm / 1000

    def load(kind):
        return np.array(
            [
                [np.load(root / kind / f"{nm}-{j}-{i}-{w}.npy") for w in NM]
                for i in range(3)
            ]
        )

    if nm == 40:
        folder = ("layout", "tuned")[j]
        full = np.array([unpack(data, folder, i, "single")[:, :, 0] for i in range(3)])
        ref = np.load(root / "full" / f"40-{j}-0-1500.npy")
        np.testing.assert_allclose(full[0, 1], ref, rtol=0, atol=1e-8)
    else:
        full = load("full")
    power = abs(full[:, :, 1:]) ** 2
    raw = load("arms")
    reflection, transmission, straight, ideal = np.moveaxis(raw, -1, 0)
    ratio = transmission / straight
    residual = ratio / ideal
    factor = factors(residual)
    phase = {
        "uncorrected": np.angle(residual),
        "calibrated": np.angle(residual / factor),
    }
    if coarse is not None:
        phase["from_40nm"] = np.angle(residual / complex_array(coarse["factor"]))
    paths = {
        "ideal": ideal,
        "calibrated": ideal * factor,
        "complex_center": ideal * np.repeat(residual[:, CENTER], 3, axis=-1),
        "measured": ratio,
    }
    if coarse is not None:
        paths["from_40nm"] = ideal * complex_array(coarse["factor"])
    models = {}
    for name, path in paths.items():
        pred = np.zeros_like(power)
        for i, b in enumerate(BIAS):
            split = np.load(root / "split" / f"{nm}-{i}.npy")
            for k, w in enumerate(NM):
                y = (np.arange(round(6.4 / dx)) + 0.5) * dx - 3.2
                q, _ = mode(y - 0.8, x[0] + 2 * b, w / 1000, dx)
                r = reflection[i, k] if name == "measured" else 0j
                pred[i, k] = network_power(split[k], q, dx, path[i, k], r)
        models[name] = {
            "power": pred.tolist(),
            "held_error": errors((pred - power)[:, HELD]),
        }
    result = {
        "full": pairs(full),
        "power": power.tolist(),
        "performance": performance(power),
        "arm": pairs(raw),
        "factor": pairs(factor),
        "phase_rad": {key: a.tolist() for key, a in phase.items()},
        "phase_error": {key: errors(a[:, HELD]) for key, a in phase.items()},
        "models": models,
    }
    if coarse is not None:
        diff = abs(power - coarse["power"])
        result["delta"] = {
            "center": errors(diff[:, CENTER]),
            "holdout": errors(diff[:, HELD]),
            "stable": bool(diff.max() < 0.005),
        }
    return result


def summarize(root, out):
    data = json.loads((ARCHIVE / "scattering.json").read_text())
    x, delays = frozen()
    result = {"wavelengths_nm": NM, "bias_um": BIAS, "geometry_sha256": SHA}
    result["splitters"] = {
        str(n): pairs(
            np.stack([np.load(root / "split" / f"{n}-{i}.npy") for i in range(3)])
        )
        for n in (40, 20)
    }
    for j, key in enumerate(("original", "adjusted")):
        old = branch(data, root, x, j, 40)
        fine = branch(data, root, x, j, 20, old)
        result[key] = {"delay": delays[j], "40": old, "20": fine}
        print(key, fine["performance"], fine["delta"], fine["phase_error"])
        for k, r in fine["models"].items():
            print(k, r["held_error"])
    result["eligible"] = [
        key
        for key in ("original", "adjusted")
        if result[key]["20"]["delta"]["stable"]
        and all(
            r["passed"]
            for nm in ("20", "40")
            for r in result[key][nm]["performance"].values()
        )
    ]
    with out.open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) == 2:
        splitters(root / "split")
    else:
        summarize(root, Path(sys.argv[2]))
