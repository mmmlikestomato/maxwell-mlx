"""120 nm block search with three etch states. Supply a fresh output directory."""

import sys
from pathlib import Path

import numpy as np
from diagnose import ROOT, eval_td, reference
from scipy.ndimage import binary_dilation, binary_erosion


def assess(x, n, ref):
    t = np.stack(
        [eval_td(y, n, ref) for y in (x, binary_erosion(x), binary_dilation(x))]
    )
    target = t.diagonal(axis1=1, axis2=2)
    leakage = t[:, ~np.eye(4, dtype=bool)]
    loss = max(0.85 - target.min(), leakage.max() - 0.01)
    return loss, t


def expand(block):
    return block.repeat(3, 0).repeat(3, 1)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    seed = np.load(ROOT / "docs/devlog/23_data/candidate.npy")
    density = seed.reshape(50, 3, 50, 3).mean(axis=(1, 3))
    n = 4000
    ref = reference(n)
    rng = np.random.default_rng(43)
    chosen = density >= 0.5
    best = np.inf
    for k in range(15):
        if k < 3:
            block = density >= (0.5, 0.4, 0.6)[k]
        else:
            block = chosen.copy()
            idx = rng.choice(block.size, 12, replace=False)
            block.flat[idx] = ~block.flat[idx]
        score, t = assess(expand(block), n, ref)
        if score < best:
            best = score
            chosen = block
        print(k, score, best, flush=True)
        np.savez(out / f"step{k}.npz", block=block, T=t)
    n = 16000
    ref = reference(n)
    baseline = None
    for name, x in (("old", seed), ("block", expand(chosen))):
        score, t = assess(x, n, ref)
        print(
            name,
            score,
            t.diagonal(axis1=1, axis2=2).min(axis=1),
            t[:, ~np.eye(4, dtype=bool)].max(axis=1),
            flush=True,
        )
        np.savez(out / f"{name}.npz", mask=x, T=t)
        quality = np.array(
            [t[0].diagonal().min(), -t[:, ~np.eye(4, dtype=bool)].max(), -score]
        )
        if name == "old":
            baseline = quality
        else:
            print("nonregression", bool(np.all(quality >= baseline)))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
