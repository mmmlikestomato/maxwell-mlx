"""MZI screening and feedback-aware comparison with the frozen couplers."""

import json
import sys
from pathlib import Path

import numpy as np
from network import BIAS, DATA, DX, WAVES, holdout, join, metrics, stage, tree

from maxwell_mlx.core import solve_tmz_slab_mode

GROUPS = ([1, 2], [0, 1, 2, 3], [0, 2], [1, 3])


def beta(width, b, w, dx):
    y = (np.arange(round(4.48 / dx)) + 0.5) * dx - 2.24
    eps = 1 + 7 * np.clip(0.5 - (abs(y) - (width / 2 + b)) / dx, 0, 1)
    n = solve_tmz_slab_mode(eps, dx, 1 / w)[0]
    return 2 * np.arcsin(np.pi * n * dx / w) / dx


def delays():
    lengths = DX * np.arange(1001)
    choices = []
    for width in np.linspace(0.20, 0.32, 61):
        k = np.array(
            [[beta(width, b, w, h) for w in WAVES] for b in BIAS for h in (DX, DX / 2)]
        )
        cross = np.cos(k[..., None] * lengths / 2) ** 2
        nodes = []
        for idx in GROUPS:
            p = cross[:, idx, :].copy()
            p[:, ::2] = 1 - p[:, ::2]
            scores = np.array([p.min((0, 1)), (1 - p).min((0, 1))])
            swap, i = np.unravel_index(scores.argmax(), scores.shape)
            nodes.append([float(lengths[i]), bool(swap), float(scores[swap, i])])
        choices.append((min(n[2] for n in nodes), float(width), nodes))
    return max(choices, key=lambda row: row[0])


def split_angle(width, gap, b, w):
    y = (np.arange(112) - 55.5) * DX
    eps = 1 + 7 * np.clip(
        0.5 - (abs(abs(y) - (width + gap) / 2) - width / 2 - b) / DX, 0, 1
    )
    n = np.array([solve_tmz_slab_mode(eps, DX, 1 / w, i)[0] for i in (0, 1)])
    k = 2 * np.arcsin(np.pi * n * DX / w) / DX
    return (k[0] - k[1]) / 2


def splitter(width):
    lengths = DX * np.arange(1, 501)
    options = []
    for gap in np.linspace(0.2, 0.32, 13):

        def angles(g, width=width):
            return np.array(
                [[split_angle(width, g, b, w) for w in WAVES] for b in BIAS]
            )

        phase = angles(gap)[..., None] * lengths
        for u in (np.arange(12) + 0.5) / 12:
            phase += (
                angles(gap + (1.6 - width - gap) * np.sin(np.pi * u / 2) ** 2)[
                    ..., None
                ]
                * 8
                / 12
            )
        error = abs(np.sin(phase) ** 2 - 0.5).max((0, 1))
        i = error.argmin()
        options.append((float(error[i]), [width, float(gap), float(lengths[i])]))
    return min(options)


def wire(q, lengths):
    t = np.diag(np.exp(-1j * q * np.array(lengths) / DX))
    z = np.zeros_like(t)
    return np.block([[z, t], [t, z]])


def mzi(s, q, delay, swap):
    pair = join(join(s, wire(q, [4, 4 + delay]), 2), s, 2)
    order = [0, 1, 3, 2] if swap else [0, 1, 2, 3]
    return pair[np.ix_(order, order)]


def simulate(x, nodes, b, w, dx=DX):
    s = stage(x, b, w, dx)
    q = beta(x[0], b, w, dx) * DX
    blocks = [mzi(s, q, *node[:2]) for node in nodes]
    connector = wire(q, [4])
    single = blocks[0][np.ix_([0, 2, 3], [0, 2, 3])]
    return s, single, tree(blocks[1:], [connector, connector])


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    score, width, nodes = delays()
    error, x = splitter(width)
    design = {"ideal_min": score, "nodes": nodes, "splitter": x, "split_error": error}
    (out / "design.json").write_text(json.dumps(design))
    print(design, flush=True)
    old = json.loads((DATA / "refine.json").read_text())["x"]
    for name, waves in (("center", WAVES), ("holdout", holdout(WAVES))):
        banks = []
        for i, b in enumerate(BIAS):
            values = [simulate(x, nodes, b, w) for w in waves]
            split, single, network = map(np.array, zip(*values, strict=True))
            keep = [j for j, w in enumerate(waves) if 1.49 < w < 1.56]
            control = np.array(
                [stage(old, b, waves[j])[np.ix_([0, 2, 3], [0, 2, 3])] for j in keep]
            )
            banks.append((split, single[keep], network, control))
            np.savez(
                out / f"{name}-{i}.npz",
                split=split,
                single=single[keep],
                network=network,
                control=control,
            )
            print(name, b, flush=True)
        split, single, network, control = map(np.array, zip(*banks, strict=True))
        dual = np.repeat([0, 1], len(waves) // 4)
        report = {
            "dual": metrics(single, dual),
            "dc": metrics(control, dual),
            "tree": metrics(network, np.repeat(np.arange(4), len(waves) // 4)),
            "split_error": float(abs(abs(split[..., 2:, 0]) ** 2 - 0.5).max()),
        }
        (out / f"{name}.json").write_text(json.dumps(report))


def fine(out, source):
    out.mkdir(parents=True, exist_ok=False)
    design = json.loads((source / "design.json").read_text())
    banks = []
    for i, b in enumerate(BIAS):
        values = [
            simulate(design["splitter"], design["nodes"], b, w, 0.02) for w in WAVES
        ]
        split, single, net = map(np.array, zip(*values, strict=True))
        banks.append((single[1:3], net))
        np.savez(out / f"center-{i}.npz", split=split, single=single[1:3], network=net)
        print(i, flush=True)
    dual, net = map(np.array, zip(*banks, strict=True))
    report = {"dual": metrics(dual, [0, 1]), "tree": metrics(net, np.arange(4))}
    (out / "center.json").write_text(json.dumps(report))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        fine(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        run(Path(sys.argv[1]))
