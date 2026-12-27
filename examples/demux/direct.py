"""Binary search from a pair.py checkpoint."""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from pair import etch, model
from scipy.ndimage import maximum_filter


def assess(f, x):
    return np.stack([f(etch(x, s)[0]) for s in (0, -1, 1)])


def limits(t):
    return t.diagonal(axis1=1, axis2=2).min(), t[:, [0, 1], [1, 0]].max()


def improves(t, old):
    low, _ = limits(t)
    return low > limits(old)[0] and np.all(
        t[:, [0, 1], [1, 0]] <= np.maximum(0.01, old[:, [0, 1], [1, 0]])
    )


def weakest(f, x, t):
    s = (0, -1, 1)[t.diagonal(axis1=1, axis2=2).min(1).argmin()]
    y, back = etch(x, s)
    _, grad = f(y, True)
    return back(grad) * (1 - 2 * x.astype(float))


def search(f, x, t, out, direction=weakest):
    """Run the M50 short-window trials, changing only the flip ranking."""
    for k in range(3):
        gain = direction(f, x, t)
        order = np.argsort(
            np.where(maximum_filter(gain, 5) == gain, gain, -np.inf).ravel()
        )[::-1]
        for count in (16, 4, 1):
            trial = x.copy()
            trial.flat[order[:count]] = ~trial.flat[order[:count]]
            v = assess(f, trial)
            ok = improves(v, t)
            np.savez(out / f"{k}-{count}.npz", mask=trial, t=v, accepted=ok)
            print(k, count, ok, *limits(v), flush=True)
            if ok:
                x, t = trial, v
                break
        else:
            break
    return x


def run(seed, out):
    out.mkdir(parents=True, exist_ok=False)
    mx.set_default_device(mx.gpu)
    with np.load(seed) as data:
        x = data["mask"].astype(bool)
        old = data["t"]
    f = model(2000)
    x = search(f, x, assess(f, x), out)
    long = assess(model(16000), x)
    np.savez(out / "final.npz", mask=x, t=long)
    print("long", improves(long, old), long.tolist())


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
