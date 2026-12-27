"""M59–63. Two-mode design, full-wave validation and a four-channel tree."""

import json
import sys
from pathlib import Path

import numpy as np

from maxwell_mlx.core import solve_tmz_slab_mode
from maxwell_mlx.demux import occupancy, optimize, rank, residuals
from maxwell_mlx.pngf.fdfd2d import FDFDGrid2D, solve_tmz_fdfd

BIAS = (0.0, -0.04, 0.04)
WAVES = np.array([1.50, 1.55])
START = [0.24, 0.24, 16.0]
BOX = [(0.20, 0.32), (0.20, 0.32), (2.0, 32.0)]


def response(x, dx, waves=WAVES, *, phase_only=False):
    """Through/cross modal powers, excluding leads, reflection and radiation."""
    width, gap, length = x
    y = (np.arange(round(3.2 / dx)) + 0.5) * dx - 1.6
    powers = []
    for b in BIAS:
        eps = 1 + 7 * occupancy(y, width, gap, b, dx)[0]
        rows = []
        for w in waves:
            beta = (
                np.array([solve_tmz_slab_mode(eps, dx, 1 / w, i)[0] for i in (0, 1)])
                * 2
                * np.pi
                / w
            )
            if min(beta) <= 2 * np.pi / w:
                raise ValueError("two guided modes required")
            phase = (beta[0] - beta[1]) * length / 2
            if phase_only:
                rows.append(phase)
                continue
            cross = np.sin(phase) ** 2
            rows.append([1 - cross, cross])
        powers.append(rows)
    return np.array(powers)


def routed(p, targets):
    return np.take_along_axis(p, np.array([[i, 1 - i] for i in targets])[None], axis=-1)


def candidate(x, dx):
    p = routed(response(x, dx), [0, 1])
    low, g = residuals(p)
    return {
        "x": list(x),
        "power": p.tolist(),
        "minimum": low,
        "violation": float(g.max()),
    }


def design():
    history = {}
    shortlist = []
    for method in ("minimax", "augmented", "random"):
        h = optimize(lambda x: routed(response(x, 0.04), [0, 1]), START, BOX, method)
        history[method] = h
        best = sorted(h, key=rank)[:3]
        shortlist.extend(candidate(r["x"], 0.02) for r in best)
        print(method, len(h), best[0]["minimum"], best[0]["x"], flush=True)
    winner = min(shortlist, key=rank)
    fine = candidate(winner["x"], 0.01)
    delta = float(np.max(abs(np.array(fine["power"]) - winner["power"])))
    print("fine", fine, "change", delta, flush=True)
    return {"history": history, "medium": shortlist, "fine": fine, "change": delta}


def stage_power(x, waves, dx):
    """TMz fundamental-mode power relative to an equal-width straight guide."""
    width, gap, length = x
    nx = round((length + 2 * (4 + 3.2)) / dx)
    ny = round(6.4 / dx)
    pad = round(0.96 / dx)
    grid = FDFDGrid2D(nx, ny, dx, npml_x=pad, npml_y=pad)
    axis = (np.arange(nx) + 0.5 - nx / 2) * dx
    y = (np.arange(ny) + 0.5 - ny / 2) * dx
    ramp = np.clip((abs(axis) - length / 2) / 4, 0, 1)
    pitch = width + gap + (1.6 - width - gap) * np.sin(np.pi * ramp / 2) ** 2
    source = round(1.6 / dx)

    power = []
    for b in BIAS:
        radius = width / 2 + b
        distance = abs(abs(y[None, :]) - pitch[:, None] / 2) - radius
        eps = 1 + 7 * np.clip(0.5 - distance / dx, 0, 1)
        single = 1 + 7 * np.clip(0.5 - (abs(y + 0.8) - radius) / dx, 0, 1)
        straight = np.broadcast_to(single, eps.shape)
        rows = []
        for w in waves:
            mode = solve_tmz_slab_mode(single, dx, 1 / w)[1]
            rhs = np.zeros_like(eps)
            rhs[source] = mode
            ref, field = [
                solve_tmz_fdfd(grid, 1 / w, material, rhs)[-1 - source]
                for material in (straight, eps)
            ]
            rows.append(
                [abs((field @ u) / (ref @ mode)) ** 2 for u in (mode, mode[::-1])]
            )
        print("FDFD", dx, b, rows, flush=True)
        power.append(rows)
    return np.asarray(power), [nx, ny]


def full_wave(x, dx=0.04):
    width, gap, _ = x
    waves = (WAVES[:, None] + np.array([-0.005, 0, 0.005])).ravel()
    p, shape = stage_power(x, waves, dx)
    channels = routed(p, [0, 0, 0, 1, 1, 1])
    report = {
        "dx": dx,
        "shape": shape,
        "waves": waves.tolist(),
        "power": p.tolist(),
        "widths": (width + 2 * np.array(BIAS)).tolist(),
        "gaps": (gap - 2 * np.array(BIAS)).tolist(),
    }
    for name, i in (("center", [1, 4]), ("holdout", [0, 2, 3, 5])):
        target, leak = channels[:, i].transpose(2, 0, 1)
        report[name] = {
            "minimum": float(target.min()),
            "maximum_leak": float(leak.max()),
            "passed": bool(target.min() > 0.85 and leak.max() < 0.01),
        }
    return report


def cascade(root, left, right):
    """Matched feed-forward tree. Port order is left0, right0, left1, right1."""
    a = root[..., 0, None] * left
    b = root[..., 1, None] * right
    return np.stack((a[..., 0], b[..., 0], a[..., 1], b[..., 1]), axis=-1)


def tree():
    waves = np.array([1.45, 1.50, 1.55, 1.60])
    stages = []
    matrices = []
    for index in ([0, 1, 2, 3], [0, 2], [1, 3]):

        def score(x, idx=index):
            return routed(response(x, 0.02, waves[idx]), [0, 1] * (len(idx) // 2))

        h = optimize(score, START, BOX, "random", seed=63)
        best = min(h, key=rank)
        stages.append(best)
        matrices.append(response(best["x"], 0.01, waves))
    p = cascade(*matrices)
    np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-12, rtol=0)
    return {
        "waves": waves.tolist(),
        "stages": stages,
        "matrices": np.array(matrices).tolist(),
        "power": p.tolist(),
        "minimum": float(p.diagonal(axis1=1, axis2=2).min()),
        "maximum_leak": float(p[:, ~np.eye(4, dtype=bool)].max()),
    }


def verified_tree(design, dx=0.04):
    stages = [stage_power(row["x"], design["waves"], dx) for row in design["stages"]]
    powers, shapes = zip(*stages, strict=True)
    t = cascade(*powers)
    return {
        "dx": dx,
        "shapes": shapes,
        "matrices": np.array(powers).tolist(),
        "power": t.tolist(),
        "minimum": float(t.diagonal(axis1=1, axis2=2).min()),
        "maximum_leak": float(t[:, ~np.eye(4, dtype=bool)].max()),
    }


def tapered(x, dx, slices=12):
    """Integrate the local modal splitting through both cosine transitions."""
    width, gap, _ = x
    phase = response(x, dx, phase_only=True)
    for u in (np.arange(slices) + 0.5) / slices:
        lead_gap = gap + (1.6 - width - gap) * np.sin(np.pi * u / 2) ** 2
        phase += response([width, lead_gap, 8 / slices], dx, phase_only=True)
    cross = np.sin(phase) ** 2
    return routed(np.stack((1 - cross, cross), axis=-1), [0, 1])


def refine(start):
    h = optimize(lambda x: tapered(x, 0.02), start, BOX, "minimax")
    best = min(h, key=rank)
    fine = tapered(best["x"], 0.01)
    delta = float(np.max(abs(fine - best["power"])))
    print("refined", best["x"], best["minimum"], delta, flush=True)
    return {
        "history": h,
        "x": best["x"],
        "fine": fine.tolist(),
        "change": delta,
        "full": full_wave(best["x"]),
    }


def run(out):
    out.mkdir(parents=True, exist_ok=False)

    def save(name, data):
        (out / (name + ".json")).write_text(json.dumps(data, allow_nan=False))

    result = design()
    save("design", result)
    save("full", full_wave(result["fine"]["x"]))
    design_tree = tree()
    save("tree", design_tree)
    save("components", verified_tree(design_tree))
    refined = refine(result["fine"]["x"])
    save("refine", refined)
    save("fine", full_wave(refined["x"], 0.02))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
