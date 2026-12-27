"""Matched-fit weak-mode audit. Print paired derivatives and reference errors as JSON."""
import json
import sys

import maxwell_mlx
import numpy as np
from maxwell_mlx.extrap import extrapolate_dft, extrapolate_dft_vjp

MODES = ("implicit", "frozen")
STEPS = (1e-5, 3e-6)
NSEEDS = 32


def trial(seed, noise, *, start=0.35, tol=1e-5, diagnostics=False, samples=400):
    # Same two-tone model and fixed observation frequency as Devlog 08 weak_probe.py.
    dt, n = 0.05, samples
    t = np.arange(n) * dt
    phase, amp, alpha = 0.21, 0.001, 0.01
    w = 2*np.pi*0.8
    strong = np.cos(2*np.pi*0.65*t)*np.exp(-0.05*t)
    eps = noise*np.random.default_rng(seed).standard_normal(n)
    def signal(dw):
        return strong + amp*np.cos((w+dw)*t+phase)*np.exp(-alpha*t) + eps
    dy = -amp*t*np.sin(w*t+phase)*np.exp(-alpha*t)
    # Independent derivative of Im(DFT) of the noise-free infinite discrete signal
    # w.r.t. angular frequency of the weak mode, probe frequency fixed.
    def series(v):
        z = np.exp((-alpha + 1j*v)*dt)
        return z/(1-z)**2
    exact = (0.5j*amp*dt**2*(np.exp(1j*phase)*series(0) -
                             np.exp(-1j*phase)*series(-2*w))).imag
    opts = dict(window_start_frac=start, decimate=2, max_poles=4, sv_tol=tol, polish=True)
    freq = np.array([0.8])
    def fit(dw):
        return extrapolate_dft(signal(dw), dt, freq, **opts)
    base = fit(0)
    ranks = [base.retained_rank]
    reasons = [base.fallback_reason]
    fds = []
    for h in STEPS:
        a, b = fit(h), fit(-h)
        reasons.extend([a.fallback_reason, b.fallback_reason])
        ranks.extend([a.retained_rank, b.retained_rank])
        fds.append(float((a.dft_completed[0,0]-b.dft_completed[0,0]).imag/(2*h)))
    row = dict(seed=seed, noise=noise, ranks=ranks, exact=float(exact), fd=fds)
    for mode in MODES:
        f, g = extrapolate_dft_vjp(signal(0), dt, freq, np.array([1j]), mode=mode, **opts)
        for key in ("lambdas", "residues", "dft_completed"):
            np.testing.assert_array_equal(getattr(f,key), getattr(base,key))
        deriv = float(g @ dy)
        row[mode] = dict(derivative=deriv, local=[abs(deriv/v-1) for v in fds],
                         physical=float(abs(deriv/exact-1)))
    if diagnostics:
        row.update(start=start, tol=tol, fallback=reasons)
    return row


if __name__ == "__main__":
    groups = []
    for noise in (1e-5, 1e-4):
        rows = [trial(i,noise) for i in range(NSEEDS)]
        valid = [r for r in rows if set(r["ranks"]) == {4}]
        stats = {"noise":noise,"rank4_all_calls":len(valid)}
        if not valid:
            raise RuntimeError("No rank-stable trials. Inspect pole estimation before comparing.")
        for m in MODES:
            local = np.array([r[m]["local"] for r in valid])
            physical = np.array([r[m]["physical"] for r in valid])
            stats[m] = dict(local_median=np.median(local,0).tolist(),
                            physical_median=float(np.median(physical)),
                            physical_lt_2pct=int(sum(physical<0.02)))
        stats['local_implicit_better'] = [sum(r["implicit"]["local"][j]<r["frozen"]["local"][j]
                                             for r in valid) for j in range(len(STEPS))]
        stats['physical_implicit_better'] = sum(r["implicit"]["physical"]<r["frozen"]["physical"] for r in valid)
        print(stats, file=sys.stderr, flush=True)
        groups.append(dict(stats=stats, trials=rows))
    data=dict(package=maxwell_mlx.__version__, numpy=np.__version__,steps=STEPS,seed_count=NSEEDS,groups=groups)
    print(json.dumps(data, indent=2, allow_nan=False))
