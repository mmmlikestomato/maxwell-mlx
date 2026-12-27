"""Postprocessing in normalized units, without modifying forward fields."""

import numpy as np


def _center(a):
    return (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:]) / 4


def _aligned(r, previous_e):
    if r.time is None:
        raise ValueError("FDFD Ez alone cannot determine magnetic fields")
    f = r.fields
    eps, mu = (_center(r.materials[k]) for k in ("eps_r", "mu_r"))
    if "Ez" in f:
        n = len(r.time)
        if n < 2 or n - 2 not in r.snapshot_steps:
            raise ValueError("need penultimate Ez snapshot, use snapshot_every=1")
        prev = r.snapshots[np.searchsorted(r.snapshot_steps, n - 2)]
        ez = _center((prev + f["Ez"]) * 0.5)
        hx = (f["Hx"][:-1] + f["Hx"][1:]) * 0.5
        hy = (f["Hy"][:, :-1] + f["Hy"][:, 1:]) * 0.5
        return eps, mu, (0, 0, ez), (hx, hy, 0)
    if previous_e is None:
        raise ValueError("TEz needs previous_e from a run one step shorter")

    def mid(key):
        a = np.asarray(previous_e[key])
        if a.shape != f[key].shape or np.iscomplexobj(a):
            raise ValueError("previous_e requires matching real Yee edges")
        return (a + f[key]) * 0.5

    x, y = mid("Ex"), mid("Ey")
    return (
        eps,
        mu,
        ((x[:, :-1] + x[:, 1:]) * 0.5, (y[:-1] + y[1:]) * 0.5, 0),
        (0, 0, f["Hz"]),
    )


def energy(r, *, previous_e=None):
    """Cell-center instantaneous (eps E²+mu H²)/2 in a.u., real nondispersive FDTD.
    E is averaged to final H time. Exclude absorbing layers for physical integrals.
    """
    eps, mu, e, h = _aligned(r, previous_e)
    return (eps * sum(a * a for a in e) + mu * sum(a * a for a in h)) * 0.5


def power_flow(r, *, previous_e=None):
    """Instantaneous cell-center (Sx,Sy) = E cross H in a.u. at final H time.
    Same real-field sampling and layer restrictions as energy().
    """
    _, _, (x, y, z), (u, v, w) = _aligned(r, previous_e)
    return y * w - z * v, z * u - x * w


def phasor_flow(e, h):
    """Mean 0.5 Re(E cross H*) in a.u. for colocated peak phasors (...,3)."""
    e, h = np.asarray(e), np.asarray(h)
    if e.shape != h.shape or e.shape[-1:] != (3,):
        raise ValueError("expected paired (...,3) phasors")
    return np.cross(e, h.conj()).real * 0.5


def spectrum(r, name, *, window="hann"):
    """Real probe one-sided complex peak amplitudes (a.u.) vs cycles/T.
    Divide rFFT by window sum, double paired bins. Exact for isolated bin tones.
    """
    m = r.monitors[name]
    if m.kind != "probe" or r.time is None or len(r.time) < 3:
        raise ValueError("need a real probe with at least three samples")
    n = len(r.time)
    if window not in ("hann", "boxcar"):
        raise ValueError("window must be hann or boxcar")
    w = np.hanning(n + 1)[:-1] if window == "hann" else np.ones(n)
    a = np.fft.rfft(w * m.values) / w.sum()
    a[1 : (n + 1) // 2] *= 2
    return np.fft.rfftfreq(n, r.config["dt"]), a


def decibels(value, *, kind, reference=1.0):
    """10 log10(P/P0) or 20 log10(|A|/A0) dB, positive reference, zero gives -inf."""
    a = np.asarray(value)
    if (
        kind not in ("power", "amplitude")
        or not np.isfinite(reference)
        or reference <= 0
    ):
        raise ValueError("use power or amplitude and positive reference")
    if kind == "power" and (np.iscomplexobj(a) or np.any(a < 0)):
        raise ValueError("power must be nonnegative real")
    with np.errstate(divide="ignore"):
        return (10 if kind == "power" else 20) * np.log10(abs(a) / reference)


def reflection_transmission(incident, reflected, transmitted):
    """Dimensionless R,T = outgoing / incident power, separated nonnegative port powers."""
    i, r, t = np.broadcast_arrays(incident, reflected, transmitted)
    if (
        any(np.iscomplexobj(v) or not np.isfinite(v).all() for v in (i, r, t))
        or np.any(i <= 0)
        or np.any(r < 0)
        or np.any(t < 0)
    ):
        raise ValueError("need positive incident and nonnegative outgoing powers")
    return r / i, t / i


def resonance(frequency, power):
    """Return sampled peak frequency (cycles/T) and Q=f_peak/FWHM for one isolated power peak.
    Interpolate nearest half-height crossings linearly, zero baseline required.
    """
    f, p = np.asarray(frequency), np.asarray(power)
    if (
        f.ndim != 1
        or f.shape != p.shape
        or len(f) < 3
        or np.iscomplexobj(p)
        or np.iscomplexobj(f)
        or not np.isfinite([f, p]).all()
        or np.any(np.diff(f) <= 0)
        or np.any(p < 0)
    ):
        raise ValueError("need increasing frequencies and finite nonnegative power")
    k = p.argmax()
    half = p[k] / 2
    left = np.flatnonzero(p[:k] <= half)
    right = np.flatnonzero(p[k + 1 :] <= half)
    if not left.size or not right.size or half <= 0 or f[k] <= 0:
        raise ValueError("unresolved positive peak or missing half-height crossings")

    def crossing(i, j):
        return f[i] + (half - p[i]) * (f[j] - f[i]) / (p[j] - p[i])

    a, b = left[-1], k + 1 + right[0]
    return f[k], f[k] / (crossing(b, b - 1) - crossing(a, a + 1))


def sensitivity(metric, x, step):
    """Central difference [M(x+h)-M(x-h)]/(2h), metric units per x, smooth fixed-seed sweep."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive")
    return (metric(x + step) - metric(x - step)) / (2 * step)
