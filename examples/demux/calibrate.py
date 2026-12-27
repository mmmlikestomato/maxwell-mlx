"""Frozen dual MZI grid check and independent bent-arm phase calibration."""

import hashlib
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from layout import layout, upper_arm
from network import BIAS, WAVES, holdout, mode
from scipy.sparse.linalg import splu

from maxwell_mlx.pngf.fdfd2d import FDFDGrid2D, build_tmz_system_matrix

ARCHIVE = Path(__file__).resolve().parents[2] / "docs/devlog/63_data"
SHA = "104343f76517d6c05a4d1ddbde02fe921274439b64fccbb2eeaac900062cb1ef"


def frozen():
    content = (ARCHIVE / "geometry.json").read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA:
        raise ValueError("M63 geometry changed")
    d = json.loads(content)
    return d["split"]["splitter"], (d["split"]["nodes"][0][0], d["adjusted"]["delay"])


@lru_cache(maxsize=4)
def order(nx, ny):
    """Nested dissection of a five-point rectangular grid."""

    def split(grid):
        if grid.size <= 128:
            yield grid.ravel()
            return
        if grid.shape[1] > grid.shape[0]:
            grid = grid.T
        k = len(grid) // 2
        yield from split(grid[:k])
        yield from split(grid[k + 1 :])
        yield grid[k]

    return np.concatenate(list(split(np.arange(nx * ny).reshape(nx, ny))))


def symmetric(eps, ports, w, dx, *, return_field=False):
    """Left reflection and right transmission for an x-mirror symmetric device."""
    nx, ny = eps.shape
    if nx % 2 or not np.allclose(eps, eps[::-1], atol=1e-10, rtol=0):
        raise ValueError("even mirror-symmetric grid required")
    pad, source, plane = [round(d / dx) for d in (0.96, 1.6, 2.64)]
    half = nx // 2
    n = half * ny
    # Push the unused right PML beyond the mirror and discard those rows.
    grid = FDFDGrid2D(half + pad + 2, ny, dx, npml_x=pad, npml_y=pad)
    a = build_tmz_system_matrix(grid, 1 / w, eps[: grid.nx])[:n, :n].tocsc()
    perm = order(half, ny)
    rhs = np.zeros((half, ny, len(ports)), complex)
    rhs[source] = np.stack([p[1] for p in ports], axis=1)
    rhs = rhs.reshape(n, -1)
    blocks = []
    responses = []
    for sign in (1, -1):
        # The next plane equals +/- the last plane by even/odd parity.
        matrix = a.copy()
        diagonal = a.diagonal()
        diagonal[-ny:] -= sign / dx**2
        matrix.setdiag(diagonal)
        lu = splu(
            matrix[perm, :][:, perm].tocsc(),
            permc_spec="NATURAL",
            diag_pivot_thresh=0.01,
            options={"SymmetricMode": True},
        )
        field = np.empty_like(rhs)
        field[perm] = lu.solve(rhs[perm])
        del lu
        if np.max(abs(matrix @ field - rhs)) > 1e-8:
            raise RuntimeError("linear residual exceeds 1e-8")
        pair = field.reshape(half, ny, -1)[plane : plane + 2]
        incoming = []
        outgoing = []
        for q, u in ports:
            first, second = u @ pair
            inc = (first * np.exp(1j * q) - second) / (2j * np.sin(q))
            incoming.append(inc * np.sqrt(np.sin(q)))
            outgoing.append((first - inc) * np.sqrt(np.sin(q)))
        if return_field:
            # One unit of incident flux in the lower left port, no other inputs.
            weights = np.linalg.solve(np.asarray(incoming), np.eye(len(ports))[:, 0])
            responses.append((field @ weights).reshape(half, ny))
        blocks.append(np.linalg.solve(np.asarray(incoming).T, np.asarray(outgoing).T).T)
    r, t = (blocks[0] + blocks[1]) / 2, (blocks[0] - blocks[1]) / 2
    if return_field:
        even, odd = responses
        return r, t, np.vstack((even + odd, (even - odd)[::-1])) / 2
    return r, t


def device(x, delay, b, w, dx):
    eps, y = layout(x, delay, b, dx)
    ports = [mode(y - center, x[0] + 2 * b, w, dx) for center in (-0.8, 0.8)]
    r, t = symmetric(eps, ports, w, dx)
    return np.r_[r[0, 0], t[:, 0]]


def run(out):
    x, delays = frozen()
    out.mkdir(parents=True, exist_ok=False)
    for dx, waves in ((0.04, [1.5]), (0.02, WAVES[1:3]), (0.02, holdout(WAVES[1:3]))):
        for i, b in enumerate(BIAS if dx == 0.02 else [0.0]):
            for j, delay in enumerate(delays):
                for w in waves:
                    start = time.monotonic()
                    values = device(x, delay, b, w, dx)
                    p = abs(values) ** 2
                    if dx == 0.04:
                        record = json.loads((ARCHIVE / "geometry.json").read_text())
                        ref = record[("original", "adjusted")[j]]["center"]["power"][0][
                            0
                        ]
                        np.testing.assert_allclose(p[1:], ref, atol=1e-8, rtol=0)
                    file = out / f"{round(dx * 1000)}-{j}-{i}-{round(1000 * w)}.npy"
                    np.save(file, values)
                    print(file.name, p, time.monotonic() - start, flush=True)


def arm(width, delay, b, w, dx):
    """Isolate all three humps. Divide by the analytic discrete straight guide."""
    nx = round(36.4 / dx)
    z = (np.arange(nx) + 0.5 - nx / 2) * dx
    eps, y = upper_arm(z, 0.8, width + 2 * b, delay, dx)
    q, u = mode(y - 0.8, width + 2 * b, w, dx)
    r, t = symmetric(eps, [(q, u)], w, dx)
    ref = np.exp(-1j * q * (nx - 1 - 2 * round(2.64 / dx)))
    ideal = np.exp(-1j * q * delay / dx)
    return np.array([r.item(), t.item(), ref, ideal])


def arms(out):
    x, delays = frozen()
    out.mkdir(parents=True, exist_ok=False)
    for dx in (0.04, 0.02):
        for waves in (WAVES[1:3], holdout(WAVES[1:3])):
            for i, b in enumerate(BIAS):
                for j, delay in enumerate(delays):
                    for w in waves:
                        start = time.monotonic()
                        values = arm(x[0], delay, b, w, dx)
                        file = out / f"{round(dx * 1000)}-{j}-{i}-{round(1000 * w)}.npy"
                        np.save(file, values)
                        _r, t, ref, ideal = values
                        print(
                            file.name,
                            abs(t) ** 2,
                            np.angle(t / ref / ideal),
                            time.monotonic() - start,
                            flush=True,
                        )


if __name__ == "__main__":
    (arms if "--arms" in sys.argv else run)(Path(sys.argv[1]))
