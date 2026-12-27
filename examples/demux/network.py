"""Frozen M63 tree and Mach-Zehnder networks with coherent port feedback."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from maxwell_mlx.core import solve_tmz_slab_mode
from maxwell_mlx.pngf.fdfd2d import FDFDGrid2D, build_tmz_system_matrix

DATA = Path(__file__).resolve().parents[2] / "docs/devlog/52_data"
BIAS = (0.0, -0.04, 0.04)
WAVES = np.array([1.45, 1.50, 1.55, 1.60])
DX = 0.04


def guide(y, width, dx=DX):
    return 1 + 7 * np.clip(0.5 - (abs(y) - width / 2) / dx, 0, 1)


def mode(y, width, w, dx=DX):
    n, u = solve_tmz_slab_mode(guide(y, width, dx), dx, 1 / w)
    return 2 * np.arcsin(np.pi * n * dx / w), u


def scattering(eps, ports, w, dx=DX):
    """Excite each side and recover S = outgoing @ inv(incoming).

    Ports are (side, q, transverse profile). Reference planes are 2.64 µm (rounded to cells)
    in from either end. Adjacent sample is one step toward the device.
    """
    pad, source, plane = [round(d / dx) for d in (0.96, 1.6, 2.64)]
    grid = FDFDGrid2D(*eps.shape, dx, npml_x=pad, npml_y=pad)
    rhs = np.zeros((*eps.shape, len(ports)), complex)
    for i, (side, _, u) in enumerate(ports):
        rhs[source if side == 0 else -1 - source, :, i] = u
    lu = splu(build_tmz_system_matrix(grid, 1 / w, eps))
    field = lu.solve(rhs.reshape(-1, len(ports))).reshape(rhs.shape)
    incoming = []
    outgoing = []
    for side, q, u in ports:
        a, b = [u @ field[k if side == 0 else -1 - k] for k in (plane, plane + 1)]
        inc = (a * np.exp(1j * q) - b) / (2j * np.sin(q))
        incoming.append(inc * np.sqrt(np.sin(q)))
        outgoing.append((a - inc) * np.sqrt(np.sin(q)))
    return np.linalg.solve(np.array(incoming).T, np.array(outgoing).T).T


def stage(x, b, w, dx=DX):
    width, gap, length = x
    nx = round((length + 14.4) / dx)
    axis = (np.arange(nx) + 0.5 - nx / 2) * dx
    ny = round(6.4 / dx)
    y = (np.arange(ny) + 0.5 - ny / 2) * dx
    ramp = np.clip((abs(axis) - length / 2) / 4, 0, 1)
    pitch = width + gap + (1.6 - width - gap) * np.sin(np.pi * ramp / 2) ** 2
    eps = guide(abs(y)[None, :] - pitch[:, None] / 2, width + 2 * b, dx)
    ports = [
        (s, *mode(y - center, width + 2 * b, w, dx))
        for s in (0, 1)
        for center in (-0.8, 0.8)
    ]
    return scattering(eps, ports, w, dx)


def link(left, right, b, w, smooth):
    axis = (np.arange(260) - 129.5) * DX
    y = (np.arange(112) - 55.5) * DX
    u = (
        0.5 + 0.5 * np.sin(np.pi * np.clip(axis / 4, -0.5, 0.5))
        if smooth
        else axis >= 0
    )
    widths = left + (right - left) * u + 2 * b
    eps = guide(y[None, :], widths[:, None])
    return scattering(
        eps, [(s, *mode(y, d + 2 * b, w)) for s, d in enumerate((left, right))], w
    )


def join(a, b, n):
    """Connect last n ports of a to first n of b. All other ports are external."""
    a11, a12 = a[:-n, :-n], a[:-n, -n:]
    a21, a22 = a[-n:, :-n], a[-n:, -n:]
    b11, b12 = b[:n, :n], b[:n, n:]
    b21, b22 = b[n:, :n], b[n:, n:]
    v = np.linalg.solve(np.eye(n) - a22 @ b11, np.hstack((a21, a22 @ b12)))
    back = b11 @ v + np.hstack((np.zeros_like(a21), b12))
    return np.vstack(
        (
            a12 @ back + np.hstack((a11, np.zeros((len(a11), len(b22))))),
            b21 @ v + np.hstack((np.zeros((len(b22), len(a11))), b22)),
        )
    )


def tree(parts, links):
    """Terminate unused inputs in matched loads, then return input and four outputs."""
    branches = [
        join(l, c[np.ix_([0, 2, 3], [0, 2, 3])], 1)
        for l, c in zip(links, parts[1:], strict=True)
    ]
    bank = np.zeros((6, 6), complex)
    for idx, branch in zip(([0, 2, 4], [1, 3, 5]), branches, strict=True):
        bank[np.ix_(idx, idx)] = branch
    return join(parts[0][np.ix_([0, 2, 3], [0, 2, 3])], bank, 2)


def frozen(out, waves=WAVES):
    out.mkdir(parents=True, exist_ok=False)
    xs = [r["x"] for r in json.loads((DATA / "tree.json").read_text())["stages"]]
    for i, b in enumerate(BIAS):
        for j, w in enumerate(waves):
            parts = np.array([stage(x, b, w) for x in xs])
            links = np.array(
                [[link(xs[0][0], x[0], b, w, s) for x in xs[1:]] for s in (False, True)]
            )
            net = np.array([tree(parts, l) for l in links])
            np.savez(out / f"{i}-{j}.npz", parts=parts, links=links, net=net)
            print(i, j, abs(links[:, :, 0, 0]) ** 2, abs(net[:, 0, 0]) ** 2, flush=True)


def holdout(waves):
    return (np.asarray(waves)[:, None] + np.array([-0.005, 0.005])).ravel()


def load_bank(folder, n):
    rows = []
    for i in range(len(BIAS)):
        cols = []
        for j in range(n):
            with np.load(folder / f"{i}-{j}.npz") as data:
                cols.append([data[key] for key in ("parts", "links", "net")])
        rows.append(cols)
    return [np.array([[v[k] for v in row] for row in rows]) for k in range(3)]


def metrics(s, targets):
    """Report worst desired power, individual leakage and input reflection."""
    p = abs(s[..., 1:, 0]) ** 2
    mask = np.eye(p.shape[-1], dtype=bool)[targets]
    intended = p[:, mask]
    leak = p[:, ~mask]
    return {
        "minimum": float(intended.min()),
        "leak": float(leak.max()),
        "reflection": float(np.max(abs(s[..., 0, 0]) ** 2)),
        "passed": bool(intended.min() > 0.85 and leak.max() < 0.01),
        "power": p.tolist(),
    }


def link_metrics(a):
    return {
        "reflection": float(np.max(abs(a.diagonal(axis1=-2, axis2=-1)) ** 2)),
        "transmission": float(np.min(abs(a[..., [0, 1], [1, 0]]) ** 2)),
    }


def summarize(out, n):
    parts, links, net = load_bank(out, n)
    targets = np.repeat(np.arange(4), n // 4)
    report = {}
    for k, name in enumerate(("step", "cosine")):
        report[name] = metrics(net[:, :, k], targets)
        report[name]["connections"] = [
            link_metrics(links[:, :, k, j]) for j in range(2)
        ]
    if n == 4:
        old = np.array(json.loads((DATA / "components.json").read_text())["matrices"])
        report["baseline_error"] = float(
            abs(abs(parts[..., 2:, 0]) ** 2 - old.transpose(1, 2, 0, 3)).max()
        )
    report["reciprocity"] = float(
        max(abs(a - a.swapaxes(-1, -2)).max() for a in (parts, links, net))
    )
    return report


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    waves = holdout(WAVES) if "--holdout" in sys.argv else WAVES
    frozen(folder, waves)
    (folder / "summary.json").write_text(json.dumps(summarize(folder, len(waves))))
