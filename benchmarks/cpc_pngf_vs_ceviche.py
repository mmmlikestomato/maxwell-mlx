"""End-to-end discrete trial speedup benchmark: maxwell-mlx PNGF vs Ceviche FDFD.

Compares 20 sequential rank-8 dielectric trial evaluations on an identical 2D TMz
open-boundary grid (60x48, npml=12, 12x12 design region):
  - ceviche : 20 fresh sparse FDFD solves via Ceviche 0.1.3 (run in ext-venv)
  - pngf    : 1 PNGFEngine2D precomputation + 20 non-mutating rank-8 Woodbury evals
  - compare : summarize speedup and verify output agreement
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

NX, NY = 60, 48
DX = 0.05
NPML = 12
FREQ = 0.8
BOX_X = slice(24, 36)  # 12 cells
BOX_Y = slice(18, 30)  # 12 cells
SRC_POS = (16, 24)
MON_X = 42
MON_Y = slice(18, 30)
N_TRIALS = 20
RANK = 8
DELTA_EPS = 1.5


def make_trials() -> list[list[tuple[int, int]]]:
    rng = np.random.default_rng(2026)
    coords = [(i, j) for i in range(BOX_X.start, BOX_X.stop) for j in range(BOX_Y.start, BOX_Y.stop)]
    trials = []
    for _ in range(N_TRIALS):
        chosen = rng.choice(len(coords), size=RANK, replace=False)
        trials.append([coords[int(k)] for k in chosen])
    return trials


def run_pngf(out_dir: Path) -> None:
    from maxwell_mlx.pngf import DesignTileMap, FDFDGrid2D, PNGFEngine2D

    grid = FDFDGrid2D(NX, NY, DX, npml_x=NPML, npml_y=NPML)
    eps_bg = np.ones((NX, NY), dtype=np.float64)
    src = np.zeros((NX, NY), dtype=np.complex128)
    src[SRC_POS[0], SRC_POS[1]] = 1.0 / (DX**2)
    tile_map = DesignTileMap.from_region(grid, BOX_X, BOX_Y, tile_size=1)
    coord_to_local = {
        (int(fi // NY), int(fi % NY)): idx for idx, fi in enumerate(tile_map.cell_flat_indices)
    }

    out_indices = [MON_X * NY + j for j in range(MON_Y.start, MON_Y.stop)]
    monitors = np.zeros((grid.n_cells, len(out_indices)), dtype=np.complex128)
    for k, fi in enumerate(out_indices):
        monitors[fi, k] = 1.0

    t0 = time.perf_counter()
    engine = PNGFEngine2D(grid, FREQ, eps_bg, tile_map, src, monitors)
    precompute_s = time.perf_counter() - t0

    trials = make_trials()
    trial_times = []
    # Warm up once
    w_idx = np.array([coord_to_local[c] for c in trials[0]], dtype=np.int64)
    _ = engine.eval_update(w_idx, np.full(RANK, DELTA_EPS))

    outputs = []
    t_all = time.perf_counter()
    for tr in trials:
        idx = np.array([coord_to_local[c] for c in tr], dtype=np.int64)
        ti = time.perf_counter()
        f_new = engine.eval_update(idx, np.full(RANK, DELTA_EPS))
        trial_times.append(time.perf_counter() - ti)
        outputs.append(float(np.sum(np.abs(f_new[:, 0]) ** 2)))
    trials_total_s = time.perf_counter() - t_all

    rec = {
        "engine": "maxwell-mlx PNGF (rank-8 Woodbury)",
        "python": platform.python_version(),
        "package": version("maxwell-mlx"),
        "grid": [NX, NY],
        "n_design_cells": int(tile_map.n_cells_des),
        "n_trials": N_TRIALS,
        "rank": RANK,
        "precompute_s": float(precompute_s),
        "trials_total_s": float(trials_total_s),
        "total_including_precompute_s": float(precompute_s + trials_total_s),
        "median_trial_ms": float(np.median(trial_times) * 1e3),
        "mean_trial_ms": float(np.mean(trial_times) * 1e3),
        "monitor_powers": outputs,
    }
    (out_dir / "pngf.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "monitor_powers"}, indent=2))


def run_ceviche(out_dir: Path) -> None:
    from ceviche import fdfd_ez
    from ceviche.constants import C_0, MU_0

    omega = 2.0 * math.pi * FREQ * C_0
    src = np.zeros((NX, NY), dtype=np.complex128)
    src[SRC_POS[0], SRC_POS[1]] = 1.0
    jz = src / (MU_0 * C_0)
    eps_bg = np.ones((NX, NY), dtype=np.float64)

    # Warm up one solve
    solver = fdfd_ez(omega, DX, eps_bg, [NPML, NPML])
    _ = solver.solve(jz)[2]

    trials = make_trials()
    trial_times = []
    outputs = []
    t_all = time.perf_counter()
    for tr in trials:
        eps_p = eps_bg.copy()
        for i, j in tr:
            eps_p[i, j] += DELTA_EPS
        ti = time.perf_counter()
        solver.eps_r = eps_p
        ez = solver.solve(jz)[2]
        trial_times.append(time.perf_counter() - ti)
        outputs.append(float(np.sum(np.abs(ez[MON_X, MON_Y]) ** 2)))
    trials_total_s = time.perf_counter() - t_all

    rec = {
        "engine": "Ceviche 0.1.3 FDFD (fresh sparse solve)",
        "python": platform.python_version(),
        "ceviche": version("ceviche"),
        "grid": [NX, NY],
        "n_trials": N_TRIALS,
        "rank": RANK,
        "trials_total_s": float(trials_total_s),
        "median_trial_ms": float(np.median(trial_times) * 1e3),
        "mean_trial_ms": float(np.mean(trial_times) * 1e3),
        "monitor_powers": outputs,
    }
    (out_dir / "ceviche.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "monitor_powers"}, indent=2))


def compare(out_dir: Path) -> None:
    p = json.loads((out_dir / "pngf.json").read_text())
    c = json.loads((out_dir / "ceviche.json").read_text())
    per_trial_speedup = c["median_trial_ms"] / p["median_trial_ms"]
    total_20_speedup = c["trials_total_s"] / p["total_including_precompute_s"]
    breakeven_trials = p["precompute_s"] / max(
        (c["median_trial_ms"] - p["median_trial_ms"]) * 1e-3, 1e-12
    )
    # Check normalized relative profile agreement across the 20 trials
    pp = np.asarray(p["monitor_powers"], dtype=np.float64)
    cp = np.asarray(c["monitor_powers"], dtype=np.float64)
    pp_n = pp / np.mean(pp)
    cp_n = cp / np.mean(cp)
    profile_rel_diff = float(np.linalg.norm(pp_n - cp_n) / np.linalg.norm(cp_n))
    summary = {
        "pngf_precompute_ms": p["precompute_s"] * 1e3,
        "pngf_median_trial_ms": p["median_trial_ms"],
        "ceviche_median_trial_ms": c["median_trial_ms"],
        "per_trial_speedup": float(per_trial_speedup),
        "end_to_end_20_trials_speedup": float(total_20_speedup),
        "breakeven_trials": float(breakeven_trials),
        "normalized_power_profile_rel_l2": profile_rel_diff,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pngf", "ceviche", "compare"])
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "pngf":
        run_pngf(args.out_dir)
    elif args.mode == "ceviche":
        run_ceviche(args.out_dir)
    else:
        compare(args.out_dir)


if __name__ == "__main__":
    main()
