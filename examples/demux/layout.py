"""Direct two-dimensional solve of the frozen dual MZI with a bent delay arm."""

import json
import sys
from pathlib import Path

import numpy as np
from network import BIAS, DX, WAVES, guide, holdout, metrics, mode, scattering
from scipy.integrate import quad
from scipy.optimize import brentq


def amplitude(delay):
    """Three 10 µm cosine humps, each tangent to the straight guide at both ends."""

    def excess(a):
        return (
            3
            * quad(
                lambda t: np.hypot(1, a * np.pi / 10 * np.sin(np.pi * t / 5)) - 1, 0, 10
            )[0]
        )

    return brentq(lambda a: excess(a) - delay, 0, 20)


def upper_arm(z, center, width, delay, dx):
    t = np.clip(z + 15, 0, 30)
    a = amplitude(delay)
    slope = a * np.pi / 10 * np.sin(np.pi * t / 5)
    upper = center + a * np.sin(np.pi * t / 10) ** 2
    y = (np.arange(round(6.4 / dx) + int(np.ceil(a / dx))) + 0.5 - round(3.2 / dx)) * dx
    top = guide(y[None, :] - upper[:, None], width * np.hypot(1, slope[:, None]), dx)
    return top, y


def layout(x, delay, b, dx=DX):
    width, gap, length = x
    width += 2 * b
    pitch = x[0] + gap
    span = 8 + length
    nx = round((2 * span + 30 + 6.4) / dx)
    z = (np.arange(nx) + 0.5 - nx / 2) * dx
    # Positive y is the longer, upper arm. Both coupling regions are identical.
    u = np.clip((abs(abs(z) - (15 + span / 2)) - length / 2) / 4, 0, 1)
    center = (pitch + (1.6 - pitch) * np.sin(np.pi * u / 2) ** 2) / 2
    top, y = upper_arm(z, center, width, delay, dx)
    bottom = guide(y[None, :] + center[:, None], width, dx)
    return np.maximum(top, bottom), y


def adjust(source, original):
    """Infer arm amplitudes before the last splitter. Ignore return waves only in this predictor."""
    design = json.loads((source / "design.json").read_text())
    width = design["splitter"][0]
    shifts = np.linspace(-0.35, 0.35, 701)
    predicted = []
    for i, b in enumerate(BIAS):
        with np.load(source / f"center-{i}.npz") as f:
            transmit = f["split"][1:3, 2:, :2]
        with np.load(original / f"center-{i}.npz") as f:
            fields = f["single"][:, 1:, 0]
        if design["nodes"][0][1]:
            transmit = transmit[:, ::-1, :]
        for j, w in enumerate(WAVES[1:3]):
            t = transmit[j]
            arms = np.linalg.solve(t, fields[j])
            q, _ = mode((np.arange(112) - 55.5) * DX, width + 2 * b, w)
            a = t[j, 0] * arms[0] + t[j, 1] * arms[1] * np.exp(-1j * q * shifts / DX)
            predicted.append(abs(a) ** 2)
    minimum = np.min(predicted, axis=0)
    k = minimum.argmax()
    return float(shifts[k]), float(minimum[k])


def run(out, source, original=None):
    out.mkdir(parents=True, exist_ok=False)
    design = json.loads((source / "design.json").read_text())
    x = design["splitter"]
    delay, swap, _ = design["nodes"][0]
    shift, prediction = adjust(source, original) if original else (0.0, None)
    delay += shift
    report = {
        "amplitude": amplitude(delay),
        "delay": delay,
        "shift": shift,
        "prediction": prediction,
    }
    print(report, flush=True)
    for label, waves in (("center", WAVES[1:3]), ("holdout", holdout(WAVES[1:3]))):
        bank = []
        for i, b in enumerate(BIAS):
            eps, y = layout(x, delay, b)
            rows = []
            for w in waves:
                ports = [
                    (s, *mode(y - center, x[0] + 2 * b, w))
                    for s in (0, 1)
                    for center in (-0.8, 0.8)
                ]
                matrix = scattering(eps, ports, w)
                order = [0, 3, 2] if swap else [0, 2, 3]
                rows.append(matrix[np.ix_(order, order)])
                print(label, i, w, eps.shape, abs(rows[-1][:, 0]) ** 2, flush=True)
            bank.append(rows)
            np.savez(out / f"{label}-{i}.npz", single=rows)
        report[label] = metrics(np.asarray(bank), np.repeat([0, 1], len(waves) // 2))
        (out / f"{label}.json").write_text(json.dumps(report[label]))
    report["grid"] = list(eps.shape)
    (out / "report.json").write_text(json.dumps(report))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
