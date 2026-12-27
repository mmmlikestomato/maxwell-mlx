"""Compare M50 and two three-state rankings from the same binary seed."""

import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from direct import assess, improves, limits, search, weakest
from pair import etch, model
from scipy.ndimage import convolve, generate_binary_structure

CROSS = generate_binary_structure(2, 1)


def flip_gain(x, state, grad):
    """Dot the state gradient with each single flip's exact etched-mask delta."""
    if state == 0:
        return np.where(x, -grad, grad)

    def cross_sum(values):
        return convolve(values, CROSS, mode="constant", cval=0)

    # A flip toggles a neighbouring output iff its other four inputs are
    # all ones (erosion) or all zeros (dilation). Outside inputs stay zero.
    count = cross_sum(x.astype(np.int8))
    others = 4 if state < 0 else 0
    add = cross_sum(grad * (count == others))
    remove = cross_sum(grad * (count == others + 1))
    return np.where(x, -remove, add)


def joint(f, x, t, *, discrete=False):
    """Average predicted gains across nominal, eroded and dilated masks."""
    gains = []
    for state in (0, -1, 1):
        y, back = etch(x, state)
        _, grad = f(y, True)
        if discrete:
            gains.append(flip_gain(x, state, grad))
        else:
            gains.append(back(grad) * (1 - 2 * x.astype(float)))
    return np.mean(gains, axis=0)


def discrete(f, x, t):
    return joint(f, x, t, discrete=True)


def compare(seed, out):
    out.mkdir(parents=True, exist_ok=False)
    mx.set_default_device(mx.gpu)
    start = time.perf_counter()
    with np.load(seed) as data:
        mask = data["mask"]
        baseline = data["t"]
    if mask.shape != (150, 150) or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a binary 150 × 150 pair.py mask")
    mask = mask.astype(bool)
    short = model(2000)
    long = model(16000)
    initial = assess(short, mask)
    original = assess(long, mask)
    np.savez_compressed(out / "seed.npz", mask=mask, short=initial, t=original)
    np.testing.assert_allclose(original, baseline, atol=1e-5, rtol=0)
    print("seed", *limits(original), flush=True)

    for direction in (weakest, joint, discrete):
        folder = out / direction.__name__
        folder.mkdir()
        print(folder.name, flush=True)
        candidate = search(short, mask, initial, folder, direction)
        result = assess(long, candidate)
        accepted = bool(improves(result, original))
        np.savez_compressed(
            folder / "final.npz", mask=candidate, t=result, accepted=accepted
        )
        print("long", accepted, *limits(result), result.tolist(), flush=True)
    mx.synchronize()
    print("seconds", time.perf_counter() - start, "peak_bytes", mx.get_peak_memory())


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
