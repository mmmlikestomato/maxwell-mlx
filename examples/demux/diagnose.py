"""Re-evaluate projection, time truncation and binary repairs for the 1x4 example."""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

base = runpy.run_path(str(Path(__file__).with_name("run.py")))
L = base["L"]
ROOT = Path(__file__).resolve().parents[2]
archive = ROOT / "docs/devlog/22_data"
mask = np.load(archive / "binary.npy")


def summary(t):
    return np.array(
        [t.diagonal().mean(), t.diagonal().min(), t[~np.eye(4, dtype=bool)].max()]
    )


def eval_td(x, steps, ref, waves=L):
    z = base["project"](base["forward"](rho=x, steps=steps, waves=waves), waves=waves)
    return abs(z[:, 2:] / ref[:, 1, None]) ** 2


def reference(n, waves=L):
    return base["project"](
        base["forward"](straight=True, steps=n, waves=waves), waves=waves
    )


def project(rho, beta):
    f = gaussian_filter(rho, 1.5)
    return (
        (f >= 0.5)
        if np.isinf(beta)
        else 0.5 + 0.5 * np.tanh(beta * (f - 0.5)) / np.tanh(beta / 2)
    )


def write(out, key, rows):
    with (out / (key + ".json")).open("x") as f:
        json.dump(rows, f, indent=2, allow_nan=False)


def projection(out, old):
    if old is None:
        a = np.load(ROOT / "docs/devlog/23_data/inputs.npz")
        last = {"rho": a["pre"], "t": a["t"]}
        after = a["post"]
    else:
        last = np.load(old / "s1_049.npz")
        after = np.load(old / "best.npy")
    np.testing.assert_array_equal(mask, project(after, np.inf))
    ref = reference(2000)
    report = {}
    for name, rho in [("pre", last["rho"]), ("post", after)]:
        for b in (16, 32, 64, 128, np.inf):
            x = project(rho, b)
            t = eval_td(x, 2000, ref)
            if name == "pre" and b == 16:
                np.testing.assert_allclose(t, last["t"], atol=1e-5, rtol=0)
            if name == "post" and np.isinf(b):
                np.testing.assert_allclose(
                    t,
                    json.loads((archive / "metrics.json").read_text())["nominal"][
                        "matrix"
                    ],
                    atol=1e-5,
                    rtol=0,
                )
            k = f"{name}_{b}"
            report[k] = {
                "T": t.tolist(),
                "gray_fraction": float(((x > 0.1) & (x < 0.9)).mean()),
                "mean_delta_eps": float(7 * abs(x.astype(float) - mask).mean()),
            }
            print(k, summary(t), report[k]["gray_fraction"], flush=True)
    write(out, "projection", report)
    np.savez_compressed(out / "inputs.npz", pre=last["rho"], post=after, t=last["t"])


def windows(out):
    old = np.loadtxt(archive / "frequency.csv", delimiter=",")
    prev = None
    rows = {}
    for n in (2000, 4000, 8000, 16000):
        ref = reference(n)
        t = eval_td(mask, n, ref)
        change = None if prev is None else float(abs(t - prev).max())
        rows[n] = {
            "T": t.tolist(),
            "vs_fd": float(abs(t - old).max()),
            "change": change,
            "ref": abs(ref[:, 1]).tolist(),
        }
        print(n, summary(t), change, rows[n]["vs_fd"], flush=True)
        prev = t
    write(out, "windows", rows)


def discrete(out):
    from maxwell_mlx.pngf.fdfd2d import FDFDGrid2D, solve_tmz_fdfd

    g = FDFDGrid2D(300, 240, 0.04, npml_x=24, npml_y=24)
    dt = base["setup"]()[0].dt
    rows = []
    for w in L:
        u = base["mode"](0.04, w)[1]
        b = np.zeros((300, 240), complex)
        b[39, 90:150] = u
        f = np.sin(np.pi * dt / w) / (np.pi * dt)
        for straight in [True, False]:
            eps = base["setup"](rho=mask, straight=straight)[1][106:406, 72:312]
            a = solve_tmz_fdfd(g, f, eps, b)
            if straight:
                norm = abs(a[239, 90:150] @ u) ** 2
            else:
                rows.append(
                    [
                        float(abs(a[239, j + 90 : j + 150] @ u) ** 2 / norm)
                        for j in (-54, -18, 18, 54)
                    ]
                )
        print(w, rows[-1], flush=True)
    write(out, "discrete", rows)


def extend(out):
    rows = json.loads((out / "windows.json").read_text())
    ref = reference(16000)
    fd = np.array(json.loads((out / "discrete.json").read_text()))
    prev = np.array(rows["16000"]["T"])
    more = {}
    for n in [32000, 64000]:
        t = eval_td(mask, n, ref)
        more[n] = {
            "T": t.tolist(),
            "change": float(abs(t - prev).max()),
            "vs_discrete": float(abs(t - fd).max()),
        }
        print(n, more[n], flush=True)
        prev = t
    write(out, "extended", more)


def score(t):
    return 1 - np.square(t - np.eye(4)).sum() / 4


def repair(out):
    from scipy.ndimage import maximum_filter

    steps = 4000
    ref = reference(steps)
    engine, eps, ds = base["adj"](1, ref)
    x = mask.copy()
    history = []
    for it in range(12):
        eps[ds] = 1 + 7 * x
        r = engine.value_and_grad(eps, steps)
        t = r.transmissions.reshape(4, 4)
        current = score(t)
        gain = (1 - 2 * x) * r.grad_eps_design
        local = np.where(maximum_filter(gain, 3) == gain, gain, -np.inf)
        order = np.argsort(local.ravel())[::-1]
        for k in [48, 16, 5, 1]:
            trial = x.copy()
            trial.flat[order[:k]] = ~trial.flat[order[:k]]
            v = eval_td(trial, steps, ref)
            accepted = bool(
                score(v) > current and v.diagonal().min() >= t.diagonal().min() * 0.95
            )
            history.append(
                {
                    "iteration": it,
                    "flips": k,
                    "before": current,
                    "after": score(v),
                    "accepted": accepted,
                    "T": v.tolist(),
                }
            )
            print(it, k, accepted, summary(v), flush=True)
            if accepted:
                x = trial
                break
        else:
            break
    np.save(out / "candidate.npy", x)
    write(out, "trials", history)


def validate(out):
    from scipy.ndimage import binary_dilation, binary_erosion

    waves = np.array([v + offset for v in L for offset in [-0.005, 0, 0.005]])
    ref = reference(16000, waves)
    rows = {}
    for label, x in [("original", mask), ("candidate", np.load(out / "candidate.npy"))]:
        for variant, y in [
            ("nominal", x),
            ("eroded", binary_erosion(x)),
            ("dilated", binary_dilation(x)),
        ]:
            t = eval_td(y, 16000, ref, waves)
            print(label, variant, summary(t[1::3]), flush=True)
            rows[label + "_" + variant] = t.tolist()
        for n in (32000, 64000):
            t = eval_td(x, n, ref, waves)
            print(label, n, summary(t[1::3]), flush=True)
            rows[label + "_" + str(n)] = t.tolist()
    write(out, "validation", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "stage",
        choices=("projection", "windows", "discrete", "extend", "repair", "validate"),
    )
    p.add_argument("--old", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "projection":
        projection(args.out, args.old)
    elif args.stage == "extend":
        extend(args.out)
    elif args.stage == "repair":
        repair(args.out)
    elif args.stage == "validate":
        validate(args.out)
    elif args.stage == "discrete":
        discrete(args.out)
    else:
        windows(args.out)
