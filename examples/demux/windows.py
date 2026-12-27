"""M52–54. Window sweep or adaptive run on the frozen M51 masks."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from direct import assess, improves
from pair import W, base, model

from maxwell_mlx.pngf.fdfd2d import FDFDGrid2D, solve_tmz_fdfd


def frequency(mask):
    grid = FDFDGrid2D(300, 240, 0.04, npml_x=24, npml_y=24)
    g, eps, _, _, ports = base["setup"](rho=mask)
    for p in ports[::3]:
        eps[331:, p - 3 : p + 3] = 1
    straight = base["setup"](straight=True)[1]
    result = []
    for w in W:
        u = base["mode"](0.04, w)[1]
        rhs = np.zeros((300, 240), complex)
        rhs[39, 90:150] = u
        freq = np.sin(np.pi * g.dt / w) / (np.pi * g.dt)
        ref, field = [
            solve_tmz_fdfd(grid, freq, a[106:406, 72:312], rhs)[239]
            for a in (straight, eps)
        ]
        result.append(
            [
                abs((field[90 + j : 150 + j] @ u) / (ref[90:150] @ u)) ** 2
                for j in (-18, 18)
            ]
        )
    return np.array(result)


def evaluate(n, masks):
    f = model(n)
    t = np.stack([assess(f, x) for x in masks])
    low = t.diagonal(axis1=2, axis2=3).min(axis=(1, 2))
    return {
        "steps": n,
        "power": t.tolist(),
        "minimum": low.tolist(),
        "worst": t.diagonal(axis1=2, axis2=3).reshape(3, -1).argmin(1).tolist(),
        "ranking": np.argsort(-low).tolist(),
        "accepted": [bool(improves(a, t[0])) for a in t[1:]],
    }


def run(out, adaptive, extend=None):
    from maxwell_mlx.demux import compare_windows, stable

    out.mkdir(parents=True, exist_ok=False)
    mx.set_default_device(mx.gpu)
    seed = Path(__file__).resolve().parents[2] / "docs/devlog/51_data/seed.npz"
    masks = np.repeat(np.load(seed)["mask"][None], 3, axis=0)
    masks[1, 122, 86] ^= True
    masks[2, 15, 88] ^= True
    rows = []
    steps = (2000, 4000, 8000, 16000, 32000)
    if extend:
        for n in steps:
            row = json.loads((extend / f"{n}.json").read_text())
            if row["steps"] != n or np.shape(row["power"]) != (3, 3, 2, 2):
                raise ValueError("invalid M52 checkpoint")
            rows.append(row)
        steps = (64000,)
    elif adaptive:
        steps = (*steps, 64000)
    for n in steps:
        row = evaluate(n, masks)
        rows.append(row)
        row["stable"] = stable(rows)
        print(n, row["minimum"], row["accepted"], row["stable"], flush=True)
        (out / f"{n}.json").write_text(json.dumps(row))
        if adaptive and row["stable"]:
            break
    fd = frequency(masks[0])
    error = abs(fd - np.array(rows[-1]["power"])[0, 0]).max()
    (out / "fd.json").write_text(json.dumps({"power": fd.tolist(), "error": error}))
    print("frequency", error)
    report = compare_windows(rows)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument(
        "--extend", type=Path, help="trusted M52 directory to extend to 64000 steps"
    )
    run(**vars(parser.parse_args()))
