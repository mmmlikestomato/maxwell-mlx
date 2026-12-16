"""Connectivity-aware & fabrication-robust Min-Max optimizers powered by PNGF."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

from maxwell_mlx.pngf.engine import PNGFEngine2D


@dataclass
class DBSResult:
    """Outputs and telemetry from a PNGF Direct Binary Search optimization."""

    best_tiles: np.ndarray  # binary (ntx, nty) array in {0, 1}
    best_score: float
    best_f_nom: np.ndarray
    best_f_ero: np.ndarray | None
    best_f_dil: np.ndarray | None
    n_evals: int
    n_accepted: int
    wall_time_s: float
    mean_eval_ms: float
    history_evals: list[int] = field(default_factory=list)
    history_scores: list[float] = field(default_factory=list)
    history_tiles: list[np.ndarray] = field(default_factory=list)
    peak_search_score: float | None = None


def _morphological_variants(
    mask_2d: np.ndarray,
    full_bg_mask: np.ndarray,
    x_slice: slice,
    y_slice: slice,
    bias_cells: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute eroded (over-etched) and dilated (under-etched) design masks with waveguide continuity.

    Applies binary erosion/dilation on the full silicon layout (design region embedded in
    static input/output waveguides) so port junctions do not artificially detach!
    """
    full = full_bg_mask.copy()
    full[x_slice, y_slice] = mask_2d.astype(bool)

    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    ero_full = binary_erosion(full, structure=struct, iterations=bias_cells, border_value=0)
    dil_full = binary_dilation(full, structure=struct, iterations=bias_cells, border_value=0)

    return ero_full[x_slice, y_slice].astype(np.float64), dil_full[x_slice, y_slice].astype(np.float64)


def _tiles_to_cell_mask(tiles: np.ndarray, tile_size: int) -> np.ndarray:
    if tile_size == 1:
        return tiles.astype(np.float64)
    return np.repeat(np.repeat(tiles.astype(np.float64), tile_size, axis=0), tile_size, axis=1)


def _is_isolated_tile(tiles: np.ndarray, ti: int, tj: int) -> bool:
    """Return True if tile (ti, tj) differs from all 4 cardinal neighbors."""
    ntx, nty = tiles.shape
    val = tiles[ti, tj]
    neighbors = []
    if ti > 0:
        neighbors.append(tiles[ti - 1, tj])
    if ti < ntx - 1:
        neighbors.append(tiles[ti + 1, tj])
    if tj > 0:
        neighbors.append(tiles[ti, tj - 1])
    if tj < nty - 1:
        neighbors.append(tiles[ti, tj + 1])
    return bool(neighbors) and all(n != val for n in neighbors)


def run_pngf_dbs(
    engine: PNGFEngine2D,
    fom_fn: Callable[[np.ndarray], float],
    *,
    eps_clad: float,
    eps_core: float,
    init_tiles: np.ndarray | None = None,
    symmetry_y: bool = False,
    connectivity_aware: bool = True,
    robust_bias_cells: int = 0,
    robust_mean_weight: float = 0.15,
    max_sweeps: int = 8,
    cleanup_tol: float = 0.003,
    fom_upper_bound: float | None = None,
    seed: int = 42,
    record_every_accept: int = 10,
) -> DBSResult:
    """Run Connectivity-Aware (and optionally Fabrication-Robust Min-Max) DBS using PNGF.

    Parameters
    ----------
    engine : PNGFEngine2D
        Precomputed Green function engine.
    fom_fn : callable
        Maps complex output matrix ``F`` (N_out, N_inc) -> scalar FoM to maximize.
    eps_clad, eps_core : float
        Binary permittivity values for ``tile == 0`` (air/cladding) and ``tile == 1`` (silicon/core).
    symmetry_y : bool
        If True, enforce mirror symmetry across the y-midline (flips symmetric tile pairs jointly).
    connectivity_aware : bool
        Prioritize tiles adjacent to existing air holes (Algorithm S2 of arXiv:2610.02821).
    robust_bias_cells : int
        If > 0, optimize the Min-Max fabrication-robust objective across
        (nominal, eroded by ``robust_bias_cells``, dilated by ``robust_bias_cells``)
        at every candidate flip!
    max_sweeps : int
        Maximum full sweeps over the tile grid.
    fom_upper_bound : float, optional
        Known finite upper bound on ``fom_fn`` (e.g. ``1.0`` for normalized transmission).
        When provided in robust mode, enables exact branch-and-bound pruning of candidate
        flips whose nominal score cannot beat the incumbent even if eroded/dilated states
        hit ``fom_upper_bound``. Disabled by default (``None``) for arbitrary user FoMs.
    """
    t0 = time.perf_counter()
    tmap = engine.tile_map
    ntx, nty = tmap.tile_grid_shape
    rng = np.random.default_rng(seed)

    if init_tiles is None:
        tiles = np.ones((ntx, nty), dtype=np.int8)
        # Seed a few symmetric air holes to break uniformity (Algorithm S2)
        n_seed = max(3, (ntx * nty) // 40)
        for _ in range(n_seed):
            ti = int(rng.integers(0, ntx))
            tj = int(rng.integers(0, (nty + 1) // 2 if symmetry_y else nty))
            tiles[ti, tj] = 0
            if symmetry_y:
                tiles[ti, nty - 1 - tj] = 0
    else:
        tiles = (np.asarray(init_tiles) > 0.5).astype(np.int8)
        if symmetry_y:
            for tj in range(nty // 2):
                tiles[:, nty - 1 - tj] = tiles[:, tj]

    # Background silicon mask for seamless port continuity during erosion/dilation
    full_bg_silicon = engine.eps_bg > 0.5 * (eps_clad + eps_core)

    def tiles_to_eps_vec(t_arr: np.ndarray) -> np.ndarray:
        return eps_clad + (eps_core - eps_clad) * tmap.tiles_to_local_eps(t_arr)

    # Sync engine to initial tile configuration
    engine.set_design_eps(tiles_to_eps_vec(tiles))

    def eval_current_robust(t_arr: np.ndarray, f_nom_override: np.ndarray | None = None) -> tuple[float, np.ndarray, np.ndarray | None, np.ndarray | None]:
        f_nom = engine.F.copy() if f_nom_override is None else f_nom_override
        s_nom = float(fom_fn(f_nom))
        if robust_bias_cells <= 0:
            return s_nom, f_nom, None, None

        cell_nom = _tiles_to_cell_mask(t_arr, tmap.tile_size)
        ero_2d, dil_2d = _morphological_variants(
            cell_nom, full_bg_silicon, tmap.x_slice, tmap.y_slice, bias_cells=robust_bias_cells
        )
        eps_ero = eps_clad + (eps_core - eps_clad) * ero_2d.ravel()
        eps_dil = eps_clad + (eps_core - eps_clad) * dil_2d.ravel()

        f_ero = engine.eval_design_eps(eps_ero)
        f_dil = engine.eval_design_eps(eps_dil)
        s_ero = float(fom_fn(f_ero))
        s_dil = float(fom_fn(f_dil))

        worst = min(s_nom, s_ero, s_dil)
        mean_s = (s_nom + s_ero + s_dil) / 3.0
        score = (1.0 - robust_mean_weight) * worst + robust_mean_weight * mean_s
        return score, f_nom, f_ero, f_dil

    def candidate_groups() -> list[tuple[list[tuple[int, int]], np.ndarray]]:
        """List independent flip groups (single tile or y-symmetric tile pair) & their local cell indices."""
        groups = []
        y_lim = (nty + 1) // 2 if symmetry_y else nty
        for ti in range(ntx):
            for tj in range(y_lim):
                coords = [(ti, tj)]
                if symmetry_y and (nty - 1 - tj) != tj:
                    coords.append((ti, nty - 1 - tj))
                locs = np.concatenate([tmap.tile_to_local[ci * nty + cj] for ci, cj in coords])
                groups.append((coords, locs))
        return groups

    groups = candidate_groups()
    best_score, best_f_nom, best_f_ero, best_f_dil = eval_current_robust(tiles)

    n_evals = 1
    n_accepted = 0
    history_evals = [0]
    history_scores = [best_score]
    history_tiles = [tiles.copy()]

    for _sweep in range(max_sweeps):
        improved_in_sweep = False

        # Partition groups: adjacent to air holes first if connectivity_aware
        if connectivity_aware:
            g1_idx, g2_idx = [], []
            for gi, (coords, _) in enumerate(groups):
                ti, tj = coords[0]
                near_hole = False
                for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ni, nj = ti + di, tj + dj
                    if 0 <= ni < ntx and 0 <= nj < nty and tiles[ni, nj] == 0:
                        near_hole = True
                        break
                (g1_idx if near_hole else g2_idx).append(gi)
            rng.shuffle(g1_idx)
            rng.shuffle(g2_idx)
            order = g1_idx + g2_idx
        else:
            order = list(range(len(groups)))
            rng.shuffle(order)

        for gi in order:
            coords, locs = groups[gi]
            old_val = int(tiles[coords[0]])
            new_val = 1 - old_val
            delta = (new_val - old_val) * (eps_core - eps_clad)

            # Sub-millisecond trial evaluation (nominal first, fast reject if already worse!)
            f_trial_nom = engine.eval_update(locs, delta)
            n_evals += 1

            if robust_bias_cells <= 0:
                trial_score = float(fom_fn(f_trial_nom))
                f_trial_ero, f_trial_dil = None, None
            else:
                # Optional exact upper-bound screen (only when caller supplies a valid bound)
                s_nom = float(fom_fn(f_trial_nom))
                if fom_upper_bound is not None:
                    upper_bound = (
                        (1.0 - robust_mean_weight) * s_nom
                        + robust_mean_weight * (s_nom + 2.0 * fom_upper_bound) / 3.0
                    )
                    if upper_bound <= best_score:
                        continue
                tiles_trial = tiles.copy()
                for ci, cj in coords:
                    tiles_trial[ci, cj] = new_val
                trial_score, _, f_trial_ero, f_trial_dil = eval_current_robust(tiles_trial, f_trial_nom)
                n_evals += 2

            if trial_score > best_score + 1e-12:
                engine.commit_update(locs, delta)
                for ci, cj in coords:
                    tiles[ci, cj] = new_val
                best_score = trial_score
                best_f_nom = f_trial_nom
                best_f_ero = f_trial_ero
                best_f_dil = f_trial_dil
                n_accepted += 1
                improved_in_sweep = True

                history_evals.append(n_evals)
                history_scores.append(best_score)
                if n_accepted % record_every_accept == 0:
                    history_tiles.append(tiles.copy())

        if not improved_in_sweep:
            break

    peak_search_score = best_score

    # Clean-up stage: remove isolated single-tile islands/holes within cleanup_tol
    if connectivity_aware and cleanup_tol > 0.0:
        for coords, locs in groups:
            ti, tj = coords[0]
            if _is_isolated_tile(tiles, ti, tj):
                old_val = int(tiles[ti, tj])
                new_val = 1 - old_val
                delta = (new_val - old_val) * (eps_core - eps_clad)
                f_trial_nom = engine.eval_update(locs, delta)
                n_evals += 1
                if robust_bias_cells <= 0:
                    trial_score = float(fom_fn(f_trial_nom))
                    f_trial_ero, f_trial_dil = None, None
                else:
                    tiles_trial = tiles.copy()
                    for ci, cj in coords:
                        tiles_trial[ci, cj] = new_val
                    trial_score, _, f_trial_ero, f_trial_dil = eval_current_robust(tiles_trial, f_trial_nom)
                    n_evals += 2
                if trial_score >= best_score - cleanup_tol:
                    engine.commit_update(locs, delta)
                    for ci, cj in coords:
                        tiles[ci, cj] = new_val
                    best_score = trial_score
                    best_f_nom = f_trial_nom
                    best_f_ero = f_trial_ero
                    best_f_dil = f_trial_dil
                    n_accepted += 1

    history_evals.append(n_evals)
    history_scores.append(best_score)
    history_tiles.append(tiles.copy())

    wall = time.perf_counter() - t0
    return DBSResult(
        best_tiles=tiles.copy(),
        best_score=best_score,
        best_f_nom=best_f_nom,
        best_f_ero=best_f_ero,
        best_f_dil=best_f_dil,
        n_evals=n_evals,
        n_accepted=n_accepted,
        wall_time_s=wall,
        mean_eval_ms=(wall * 1e3) / max(n_evals, 1),
        history_evals=history_evals,
        history_scores=history_scores,
        history_tiles=history_tiles,
        peak_search_score=peak_search_score,
    )
