"""Recompute horn candidates and audit separately recomputed solver reports."""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from maxwell_mlx import design as d

root = Path(__file__).resolve().parents[1]
horn = runpy.run_path(str(root / "examples/horn.py"))


def evaluate(x, n):
    path = sum(c * horn["wall"](kind, n) for c, kind in zip(x / x.sum(), horn["TYPES"]))
    points, w, res = horn["solve_path"](path)
    p = horn["pattern"](points, w)
    peaks = find_peaks(p)[0]
    side = p[peaks[peaks != p.argmax()]].max()
    assert res < 1e-8 and horn["ANGLES"][p.argmax()] == 0
    return p, {"width": horn["width"](p), "side": 10 * np.log10(side)}


def search():
    controls = []
    for x, target in zip(np.eye(3), [23.35, 25.50, 21.44]):
        _, m = evaluate(x, 48)
        assert abs(m["width"] - target) < 0.02
        controls.append(m)
    problem = d.Problem(
        "horn-mix-v1",
        [0.5, 0.2, 0.3],
        lambda x: evaluate(x, 24)[1],
        [d.Goal("width"), d.Goal("side", weight=0.2)],
        bounds=(0.001, 1),
    )
    history = d.optimize(problem, "ga", 24)
    best = np.array(min(history, key=d.rank)["x"])
    coarse, _ = evaluate(best, 24)
    fine, metrics = evaluate(best, 48)
    delta = abs(coarse - fine).max()
    assert delta < 0.03
    return {
        "controls": controls,
        "best": metrics,
        "weights": (best / best.sum()).tolist(),
        "delta": delta,
        "front": d.pareto(history),
    }


def demux(folder):
    rows = json.loads((folder / "validation.json").read_text())
    mask = np.load(folder / "candidate.npy")
    states, flags = d.fabrication(mask, 3)
    waves = np.array(
        [w + j for w in [1.45, 1.5, 1.55, 1.6] for j in [-0.005, 0, 0.005]]
    )
    f = 1 / waves
    table = d.conditions(
        {k: rows["candidate_" + k] for k in states},
        f,
        lambda v, _: np.array(v),
        holdout=f[np.arange(12) % 3 != 1],
    )
    a, b, c = (
        table["values"][0],
        np.array(rows["candidate_32000"]),
        np.array(rows["candidate_64000"]),
    )
    change = [abs(a - b).max(), abs(b - c).max()]
    assert max(change) < 0.005
    selected = c[~table["holdout"]]
    wanted = c[np.arange(12), np.arange(12) // 3]
    return {
        "change": change,
        "mean": selected.diagonal().mean(),
        "weakest": selected.diagonal().min(),
        "leak": selected[~np.eye(4, dtype=bool)].max(),
        "held_min": wanted[table["holdout"]].min(),
        "short_cells": {k: int(v.sum()) for k, v in flags.items()},
        "worst_state": float(
            np.diagonal(table["values"][:, ~table["holdout"]], axis1=1, axis2=2).min()
        ),
    }


def split_search():
    """Optimize a symmetric central insert in the original splitter geometry."""
    from maxwell_mlx.core import solve_tmz_slab_mode
    from maxwell_mlx.pngf import DesignTileMap, FDFDGrid2D, PNGFEngine2D, solve_tmz_fdfd

    ex = runpy.run_path(str(root / "examples/02_splitter_pngf_robust.py"))
    grid = FDFDGrid2D(104, 84, 0.05)
    region = (slice(32, 72), slice(22, 62))
    bg = ex["build_splitter_background"](104, 84, 8, 42, 30, 54, region[0], 1.0, 8.0)
    tiles = DesignTileMap.from_region(grid, *region, tile_size=2)
    freqs = [1 / 1.55, 1 / 1.56]
    engines = {}
    for f in freqs:
        profile = np.ones(24)
        profile[8:16] = 8
        _, mode = solve_tmz_slab_mode(profile, 0.05, f)
        src = np.zeros_like(bg, complex)
        src[18, 30:54] = mode
        mon = np.zeros((*bg.shape, 2), complex)
        mon[85, 18:42, 0] = mode
        mon[85, 42:66, 1] = mode
        ref = np.ones_like(bg)
        ref[:, 38:46] = 8
        norm = abs(mode @ solve_tmz_fdfd(grid, f, ref, src)[85, 30:54]) ** 2
        m = mon.reshape(-1, 2)
        engines[f] = (PNGFEngine2D(grid, f, bg, tiles, src, m), norm, m, src)

    def states(x):
        half = np.zeros((20, 10))
        half[6:14, 7:] = x
        return d.fabrication(d.tiles(np.c_[half, half[:, ::-1]], 2), 2)[0]

    def solve(mask, fs, full=False):
        eps = 1 + 7 * mask
        rows = []
        for f in fs:
            eng, norm, m, src = engines[f]
            if full:
                material = bg.copy()
                material[region] = eps
                field = solve_tmz_fdfd(grid, f, material, src)
                amp = m.T @ field.ravel()
            else:
                amp = eng.eval_design_eps(eps.ravel())[:, 0]
            rows.append(abs(amp) ** 2 / norm)
        return np.array(rows)

    def measure(x):
        table = d.conditions(states(x), freqs, solve)["values"]
        return {"worst_port": table.min(), "mean": table.mean()}

    problem = d.Problem(
        "insert-v1", np.ones((8, 3)), measure, [d.Goal("worst_port", True)], binary=True
    )
    history = d.optimize(problem, "dbs", 24)
    best = min(history, key=d.rank)
    variants = states(best["x"])
    fast = d.conditions(variants, freqs, solve)["values"]
    full = np.stack([solve(v, freqs, True) for v in variants.values()])
    error = np.linalg.norm(fast - full) / np.linalg.norm(full)
    assert error < 1e-9
    return {
        "start": history[0]["metrics"],
        "best": best,
        "relative_error": error,
        "power": full.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    splitter = json.loads((folder / "examples.json").read_text())["splitter"]
    error = splitter["final_pngf_vs_fdfd_rel_error"]
    assert error < 1e-9
    print(
        json.dumps(
            {
                "horn": search(),
                "split_search": split_search(),
                "splitter_error": error,
                "demux": demux(folder / "td"),
            },
            indent=2,
        )
    )
