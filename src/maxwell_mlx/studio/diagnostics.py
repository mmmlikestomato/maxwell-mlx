"""Per-step TMz diagnostics. Ports lie on Hy edges outside the CPML."""

import numpy as np


def sites(d):
    m = d.get("monitors")
    if m is None:
        end = d["nx"] - d["pml"] - 2
        span = end - d["sx"]
        if span < 6:
            return (d["sx"], d["sy"], d["pml"] + 1, end - 1)
        return (
            d["sx"] + round(0.65 * span),
            d["sy"],
            d["sx"] + round(0.16 * span),
            d["sx"] + round(0.78 * span),
        )
    if not isinstance(m, list) or len(m) != 4 or any(type(i) is not int for i in m):
        raise ValueError("Invalid monitors")
    return tuple(m)


def validate_sites(d):
    x, y, a, b = sites(d)
    p = d["pml"]
    if not (
        p < x < d["nx"] - p - 1
        and p < y < d["ny"] - p - 1
        and p < a < b < d["nx"] - p - 2
    ):
        raise ValueError(
            "Keep probe and A < B inside the non-PML grid. Reset monitors."
        )


def fft(values, dt_fs):
    """One-sided peak amplitude with a periodic Hann window, frequency in THz."""
    n = len(values)
    if n < 3:
        return np.array([]), np.array([])
    w = np.hanning(n + 1)[:-1]
    a = abs(np.fft.rfft(w * values)) / w.sum()
    a[1 : (n + 1) // 2] *= 2
    return np.fft.rfftfreq(n, dt_fs / 1000), a


def reason(d):
    if d.get("guided"):
        return "Guided mode · flux only"
    _, _, a, b = sites(d)
    if not d["pml"] or d["pulse"]:
        return "R/T needs CW + CPML"
    if a <= d["sx"]:
        return "Place A right of source"
    if any(
        o["x"] - o["w"] / 2 <= a + 1 or o["x"] + o["w"] / 2 >= b for o in d["objects"]
    ):
        return "Enclose objects between A and B"
    if "cad" in d:
        from .model import material

        try:
            e = material(d)
        except ValueError as exc:
            return str(exc)
        if np.any(e[: a + 2] != 1) or np.any(e[b:] != 1):
            return "Enclose layers between A and B"
    cycles = d["steps"] * d["dx"] * d["courant"] / np.sqrt(2) / d["wavelength"]
    if cycles < 10 or d["steps"] * d["courant"] / np.sqrt(2) < 2 * (b - d["sx"]):
        return "Extend run for CW reference"
    if d["wavelength"] < 6 * d["dx"]:
        return "Refine source sampling"
    return ""


def flux(e, h, dx):
    """Signed, time-averaged +x flux of coincident peak phasors."""
    return -0.5 * dx * np.sum((e * h.conj()).real, axis=-1)


class Monitor:
    def __init__(self, d):
        self.x, self.y, a, b = sites(d)
        self.ports = np.array([a, b])
        m = d["pml"] + 1
        self.span = slice(m, -m)
        self.dx = d["dx"]
        self.ratio = d["courant"] / np.sqrt(2)
        self.old = np.zeros((2, 2, d["ny"] - 2 * m))
        self.hy = np.zeros_like(self.old[0])
        self.ph = np.zeros((2, *self.hy.shape), complex)
        n = d["steps"]
        w = np.hanning(n // 2 + 1)[:-1]
        self.weights = np.zeros(n, complex)
        if w.sum() > 0:
            t = np.arange(n - len(w), n) + 0.5
            self.weights[-len(w) :] = (
                2
                * w
                / w.sum()
                * np.exp(-2j * np.pi * self.ratio * self.dx * t / d["wavelength"])
            )

    def sample(self, k, ez):
        # Yee update from E(k-1) to H(k-1/2), mu_r=1. Average E in space and time.
        new = np.stack([ez[self.ports + i, self.span] for i in (0, 1)]).astype(float)
        self.hy += self.ratio * (self.old[1] - self.old[0])
        e = 0.25 * (new[0] + new[1] + self.old[0] + self.old[1])
        self.old = new
        weight = self.weights[k - 1]
        self.ph[0] += weight * e
        self.ph[1] += weight * self.hy
        power = -self.dx * np.sum(e * self.hy, axis=1)
        return float(ez[self.x, self.y]), *map(float, power)


def ratios(d, signal, reference):
    dx = d["dx"]
    inc, empty_out = flux(*reference, dx)
    if not np.isfinite([inc, empty_out]).all() or min(inc, empty_out) <= 1e-20:
        raise ValueError("No forward reference power")
    back = -flux(*(signal - reference), dx)[0]
    output = flux(*signal, dx)[1]
    return [
        float(v)
        for v in (
            d["wavelength"],
            inc,
            back,
            output,
            empty_out,
            output / inc,
            back / inc,
            output / empty_out,
        )
    ]
