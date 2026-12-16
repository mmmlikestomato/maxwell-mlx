"""Audit fixed-frequency DFT sensitivities against damped cosine series and local fits."""

import json
import warnings

import numpy as np

from maxwell_mlx.extrap import matrix_pencil as mp

DT = 0.05


def trial(f=0.65, sep=None, damping=0.01, n=400, noise=0.0, seed=42, tol=1e-5):
    """Move the first pole pair. Hold the probe frequency, second pair and noise fixed."""
    t = np.arange(n) * DT
    freq = np.array([f])

    def pole(v):
        return np.exp((-damping + 2j * np.pi * v) * t + 0.21j)

    def exact(v):
        # The two signed frequencies are needed for a real-valued cosine.
        r = np.exp(DT * (-damping + 2j * np.pi * (np.array([v, -v]) - f)))
        c = 0.5 * DT * np.exp(1j * np.array([0.21, -0.21]))
        ds = c * (2j * np.pi * DT) * np.array([1, -1]) * r / (1 - r) ** 2
        return (c / (1 - r)).sum(), ds.sum()

    y = pole(f).real + noise * np.random.default_rng(seed).standard_normal(n)
    dy = (2j * np.pi * t * pole(f)).real
    s, ds = exact(f)
    if sep is not None:
        y += 0.7 * pole(f + sep).real
        s += 0.7 * exact(f + sep)[0]

    options = dict(window_start_frac=0.4, max_poles=4 if sep is not None else 2, sv_tol=tol)
    result, g = mp.extrapolate_dft_vjp(y, DT, freq, np.array([1j]), **options)

    def local(h):
        a = mp.extrapolate_dft(y + h * dy, DT, freq, **options)
        b = mp.extrapolate_dft(y - h * dy, DT, freq, **options)
        fd = (a.dft_completed - b.dft_completed)[0, 0].imag / (2 * h)
        return float(fd), [len(a.lambdas), len(b.lambdas)]

    v = g @ dy
    fd, rank = local(1e-7)
    fd2, _ = local(5e-8)
    return dict(
        f=f, sep=sep, damping=damping, n=n, noise=noise, tol=tol,
        rank=len(result.lambdas), ranks_fd=rank, fit=result.fit_rel_error,
        spectrum=abs(result.dft_completed[0, 0] / s - 1),
        exact=ds.imag, vjp=v, fd=fd, fd_half=fd2,
        vs_inf=abs(v / ds.imag - 1) if ds.imag else None,
        vs_fd=abs(v - fd) / max(abs(fd), 1e-14),
        fd_drift=abs(fd - fd2) / max(abs(fd2), 1e-14),
    )


def controls():
    """Record both rejection and silent fallback for inputs outside the usual fit regime."""
    t = np.arange(128) * DT
    signal = np.exp(-0.05 * t) * np.cos(2 * np.pi * 0.65 * t)
    settings = [
        ("dc", np.ones(128), 0.0, {}),
        ("zero", np.zeros(128), 0.65, {}),
        ("undamped", np.cos(2 * np.pi * 0.65 * t), 0.65, {}),
        ("nondecay", np.exp(1e-5 * t) * np.cos(2 * np.pi * 0.65 * t), 0.65, {}),
        ("imaginary", 1j * signal, 0.65, {}),
        ("invalid_mode", signal, 0.65, dict(mode="typo")),
        ("negative_window", signal, 0.65, dict(window_start_frac=-1)),
        ("empty_window", signal, 0.65, dict(window_start_frac=1)),
        ("negative_dt", signal, 0.65, dict(dt=-DT)),
        ("wrong_channels", np.column_stack([signal, 2 * signal]), 0.65, {}),
        ("wrong_freqs", signal, 0.65, dict(cotangent=np.ones(2))),
    ]
    for name, y, f, opts in settings:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                r, g = mp.extrapolate_dft_vjp(
                    y, opts.pop("dt", DT), np.array([f]), opts.pop("cotangent", np.ones(1)), **opts
                )
                rec = dict(
                    case=name, rank=len(r.lambdas), n0=r.n0, fit=r.fit_rel_error,
                    direct=float(np.linalg.norm(r.dft_direct)),
                    completed=float(np.linalg.norm(r.dft_completed)),
                    grad_shape=list(g.shape), input_shape=list(y.shape),
                    grad_norm=float(np.linalg.norm(g)),
                )
            except Exception as exc:
                rec = dict(case=name, error=type(exc).__name__, reason=str(exc))
            rec["warnings"] = [str(w.message) for w in caught]
        yield rec


if __name__ == "__main__":
    data = [trial(sep=s) for s in (None, 0.02, 0.005, 0.001, 0.0002, 0.0001, 0.00001, 0.0)]
    data.extend(trial(sep=s, tol=1e-10) for s in (0.001, 0.0005, 0.0004, 0.0002, 0.0001))
    data.extend(trial(f=f) for f in (0.1, 0.01, 0.001, 0.0001, 0.00001, 0.0))
    data.extend(trial(n=n) for n in (1, 8, 9, 10, 11, 12, 16, 24, 64))
    data.extend(trial(noise=noise) for noise in (0.001, 0.01, 0.1, 0.3))
    data.extend(trial(damping=a) for a in (0.001, 0.0001, 1e-5, 1e-7))
    print(json.dumps(dict(trials=data, controls=list(controls())), indent=2, allow_nan=False))
