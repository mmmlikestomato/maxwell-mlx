"""Precomputed Numerical Green Function (PNGF) Engine with Exact Woodbury Low-Rank Updates.

Inspired by arXiv:2610.02821 ("Fast Nanophotonic Inverse Design using Precomputed
Numerical Green Functions", Stanford / UC Berkeley, Oct 2026).

Exact algebraic reduction (zero approximation vs full-wave 2D FDFD):
    Given static background A_0 = D_curl - k0^2 * diag(eps_bg), design region
    indices (or tile groups) mapped by G, sources B, and output mode projections S:
        Z_dd = G^T A^{-1} G     (N_des x N_des)
        Z_od = S^T A^{-1} G     (N_out x N_des)
        E_d  = G^T A^{-1} B     (N_des x N_inc)
        F    = S^T A^{-1} B     (N_out x N_inc)

    For ANY sparse permittivity perturbation delta_eps on subset I (|I| = M << N_des):
        D = -k0^2 * diag(delta_eps)
        K = I_M + D @ Z_dd[I, I]
        F_new = F - Z_od[:, I] @ (K^{-1} @ (D @ E_d[I, :]))

    And exact full-wave output gradients w.r.t. ALL N_des variables simultaneously:
        dF / d(eps_p) = +k0^2 * Z_od[:, p] * E_d[p, :]
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from maxwell_mlx.pngf.fdfd2d import FDFDGrid2D, build_tmz_curl_operator, build_tmz_system_matrix


@dataclass(frozen=True)
class DesignTileMap:
    """Maps coarse optimizable tiles (or 1x1 pixels) to flattened 2D FDFD grid indices.

    If ``tile_size == 1`` and ``symmetry_y == False``, each design variable is 1 Yee cell.
    If ``tile_size > 1`` (e.g., 2x2 cells = 80x80 nm tile), every tile controls a block
    of ``tile_size**2`` cells; PNGF reduces the problem strictly to ``n_cells_des`` while
    grouping updates per tile via rank-M Woodbury updates!
    """

    nx: int
    ny: int
    x_slice: slice
    y_slice: slice
    tile_size: int = 1
    cell_flat_indices: np.ndarray = None  # shape (N_cells_des,)
    tile_to_local: list[np.ndarray] = None  # len N_tiles, each holds local indices in [0, N_cells_des)
    tile_grid_shape: tuple[int, int] = (0, 0)

    @classmethod
    def from_region(
        cls,
        grid: FDFDGrid2D,
        x_slice: slice,
        y_slice: slice,
        tile_size: int = 1,
    ) -> DesignTileMap:
        x0, x1 = int(x_slice.start), int(x_slice.stop)
        y0, y1 = int(y_slice.start), int(y_slice.stop)
        w, h = x1 - x0, y1 - y0
        if w % tile_size != 0 or h % tile_size != 0:
            raise ValueError(
                f"Design region ({w}, {h}) must be divisible by tile_size={tile_size}."
            )

        # Enumerate all grid cells inside [x0:x1, y0:y1]
        flat_list = []
        coord_to_local: dict[tuple[int, int], int] = {}
        for i in range(x0, x1):
            for j in range(y0, y1):
                coord_to_local[(i, j)] = len(flat_list)
                flat_list.append(i * grid.ny + j)

        ntx, nty = w // tile_size, h // tile_size
        tile_to_local: list[np.ndarray] = []
        for ti in range(ntx):
            for tj in range(nty):
                locs = []
                for di in range(tile_size):
                    for dj in range(tile_size):
                        locs.append(coord_to_local[(x0 + ti * tile_size + di, y0 + tj * tile_size + dj)])
                tile_to_local.append(np.array(locs, dtype=np.int64))

        return cls(
            nx=grid.nx,
            ny=grid.ny,
            x_slice=x_slice,
            y_slice=y_slice,
            tile_size=tile_size,
            cell_flat_indices=np.array(flat_list, dtype=np.int64),
            tile_to_local=tile_to_local,
            tile_grid_shape=(ntx, nty),
        )

    @property
    def n_cells_des(self) -> int:
        return int(self.cell_flat_indices.size)

    @property
    def n_tiles(self) -> int:
        return len(self.tile_to_local)

    def tiles_to_local_eps(self, tile_vals: np.ndarray) -> np.ndarray:
        """Expand a (ntx, nty) tile array into the (n_cells_des,) cell permittivity vector."""
        arr = np.asarray(tile_vals, dtype=np.float64).reshape(-1)
        out = np.empty(self.n_cells_des, dtype=np.float64)
        for idx_t, locs in enumerate(self.tile_to_local):
            out[locs] = arr[idx_t]
        return out

    def local_eps_to_full(self, eps_bg: np.ndarray, local_eps: np.ndarray) -> np.ndarray:
        """Scatter local design-cell permittivities back into a full (nx, ny) array."""
        full = np.array(eps_bg, dtype=np.float64, copy=True).ravel()
        full[self.cell_flat_indices] = np.asarray(local_eps, dtype=np.float64)
        return full.reshape(self.nx, self.ny)


class PNGFEngine2D:
    """Exact Precomputed Numerical Green Function engine for 2D TMz inverse design.

    Supports:
        - Single-pass sparse LU precomputation of (Z_dd, Z_od, E_d, F)
        - Sub-millisecond trial evaluation for arbitrary rank-M updates (``eval_update``)
        - Fast state commit on accepted updates (``commit_update``)
        - Exact full-wave evaluation of perturbed geometries (e.g., eroded/dilated masks)
          directly from the current state without mutating state (``eval_full_eps``)
        - Free O(N_des) exact adjoint gradients ``dF / d(eps_r)`` (``output_gradients``)
    """

    def __init__(
        self,
        grid: FDFDGrid2D,
        freq: float,
        eps_bg: np.ndarray,
        tile_map: DesignTileMap,
        sources: np.ndarray,
        monitors: np.ndarray,
        *,
        d_curl: sp.csc_matrix | None = None,
    ) -> None:
        self.grid = grid
        self.freq = float(freq)
        self.k0 = 2.0 * math.pi * self.freq
        self.k0_sq = self.k0**2
        self.tile_map = tile_map
        self.eps_bg = np.asarray(eps_bg, dtype=np.float64).copy()

        # Normalize shapes: B -> (N, N_inc), S -> (N, N_out)
        b_mat = np.asarray(sources, dtype=np.complex128)
        if b_mat.ndim == 2 and b_mat.shape == (grid.nx, grid.ny):
            b_mat = b_mat.reshape(grid.n_cells, 1)
        elif b_mat.ndim == 1:
            b_mat = b_mat.reshape(grid.n_cells, 1)
        self._B = b_mat

        s_mat = np.asarray(monitors, dtype=np.complex128)
        if s_mat.ndim == 2 and s_mat.shape == (grid.nx, grid.ny):
            s_mat = s_mat.reshape(grid.n_cells, 1)
        elif s_mat.ndim == 1:
            s_mat = s_mat.reshape(grid.n_cells, 1)
        self._S = s_mat

        self.n_inc = self._B.shape[1]
        self.n_out = self._S.shape[1]
        self.n_des = tile_map.n_cells_des
        self._d_curl = build_tmz_curl_operator(grid, self.freq) if d_curl is None else d_curl

        # Precompute once via single sparse LU factorization
        t0 = time.perf_counter()
        a0 = build_tmz_system_matrix(grid, self.freq, self.eps_bg, d_curl=self._d_curl)
        lu = spla.splu(a0)
        self.lu_time_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        # Solve A_0^{-1} B
        e0_full = lu.solve(self._B)  # (N, N_inc)
        des_idx = tile_map.cell_flat_indices

        # Background fields & outputs
        self.E_d = e0_full[des_idx, :].copy()  # (N_des, N_inc)
        self.F = (self._S.T @ e0_full).copy()  # (N_out, N_inc)

        # Solve A_0^{-1} G in chunks to keep temporary RAM tiny on 16 GB M3
        self.Z_dd = np.empty((self.n_des, self.n_des), dtype=np.complex128)
        self.Z_od = np.empty((self.n_out, self.n_des), dtype=np.complex128)
        chunk = 64
        for start in range(0, self.n_des, chunk):
            end = min(start + chunk, self.n_des)
            m = end - start
            rhs_g = np.zeros((grid.n_cells, m), dtype=np.complex128)
            rhs_g[des_idx[start:end], np.arange(m)] = 1.0
            sol_g = lu.solve(rhs_g)  # (N, m)
            self.Z_dd[:, start:end] = sol_g[des_idx, :]
            self.Z_od[:, start:end] = self._S.T @ sol_g

        self.precompute_time_s = time.perf_counter() - t0
        self.green_solve_time_s = time.perf_counter() - t1

        # Keep clean copies of background state for fast reset / exact baseline
        self._Z_dd_bg = self.Z_dd.copy()
        self._Z_od_bg = self.Z_od.copy()
        self._E_d_bg = self.E_d.copy()
        self._F_bg = self.F.copy()
        self.eps_des = self.eps_bg.ravel()[des_idx].copy()

    @property
    def matrix_memory_mb(self) -> float:
        total = self.Z_dd.nbytes + self.Z_od.nbytes + self.E_d.nbytes + self.F.nbytes
        return total / (1024**2)

    def reset(self) -> None:
        """Reset active PNGF state back to the precomputed background."""
        self.Z_dd = self._Z_dd_bg.copy()
        self.Z_od = self._Z_od_bg.copy()
        self.E_d = self._E_d_bg.copy()
        self.F = self._F_bg.copy()
        self.eps_des = self.eps_bg.ravel()[self.tile_map.cell_flat_indices].copy()

    def eval_update(
        self,
        local_indices: np.ndarray,
        delta_eps: np.ndarray | float,
    ) -> np.ndarray:
        """Evaluate exact new output matrix F_new for a trial perturbation without mutating state.

        Cost: O(M^3 + N_out * M * N_inc) — sub-millisecond for M <= 100!
        """
        idx = np.asarray(local_indices, dtype=np.int64)
        m = idx.size
        if m == 0:
            return self.F.copy()

        d_vec = np.broadcast_to(np.asarray(delta_eps, dtype=np.complex128), (m,))
        neg_k2_d = -self.k0_sq * d_vec  # diagonal of Delta A

        if m == 1:
            i0 = int(idx[0])
            denom = 1.0 + neg_k2_d[0] * self.Z_dd[i0, i0]
            x_inc = (neg_k2_d[0] / denom) * self.E_d[i0 : i0 + 1, :]
            return self.F - self.Z_od[:, i0 : i0 + 1] @ x_inc

        z_sub = self.Z_dd[np.ix_(idx, idx)]  # (M, M)
        k_mat = (neg_k2_d[:, None] * z_sub)
        k_mat[np.arange(m), np.arange(m)] += 1.0
        rhs = neg_k2_d[:, None] * self.E_d[idx, :]  # (M, N_inc)
        x_inc = np.linalg.solve(k_mat, rhs)
        return self.F - self.Z_od[:, idx] @ x_inc

    def commit_update(
        self,
        local_indices: np.ndarray,
        delta_eps: np.ndarray | float,
    ) -> np.ndarray:
        """Apply an accepted rank-M permittivity update in-place to (Z_dd, Z_od, E_d, F)."""
        idx = np.asarray(local_indices, dtype=np.int64)
        m = idx.size
        if m == 0:
            return self.F

        d_vec = np.broadcast_to(np.asarray(delta_eps, dtype=np.complex128), (m,))
        neg_k2_d = -self.k0_sq * d_vec

        if m == 1:
            i0 = int(idx[0])
            scale = neg_k2_d[0] / (1.0 + neg_k2_d[0] * self.Z_dd[i0, i0])
            z_col = self.Z_dd[:, i0 : i0 + 1]  # (N_des, 1)
            z_row = self.Z_dd[i0 : i0 + 1, :]  # (1, N_des)
            zo_col = self.Z_od[:, i0 : i0 + 1]  # (N_out, 1)
            e_row = self.E_d[i0 : i0 + 1, :]  # (1, N_inc)

            self.F = self.F - (scale * zo_col) @ e_row
            self.E_d = self.E_d - (scale * z_col) @ e_row
            self.Z_od = self.Z_od - (scale * zo_col) @ z_row
            self.Z_dd = self.Z_dd - (scale * z_col) @ z_row
        else:
            z_sub = self.Z_dd[np.ix_(idx, idx)]
            k_mat = neg_k2_d[:, None] * z_sub
            k_mat[np.arange(m), np.arange(m)] += 1.0

            # Solve K @ [X_inc, Y_dd] = diag(-k0^2 d) @ [E_d[I], Z_dd[I]] in one LAPACK call
            rhs_e = neg_k2_d[:, None] * self.E_d[idx, :]
            rhs_z = neg_k2_d[:, None] * self.Z_dd[idx, :]
            rhs_all = np.concatenate([rhs_e, rhs_z], axis=1)
            sol_all = np.linalg.solve(k_mat, rhs_all)
            x_inc = sol_all[:, : self.n_inc]
            y_dd = sol_all[:, self.n_inc :]

            z_cols = self.Z_dd[:, idx]  # (N_des, M)
            zo_cols = self.Z_od[:, idx]  # (N_out, M)

            self.F = self.F - zo_cols @ x_inc
            self.E_d = self.E_d - z_cols @ x_inc
            self.Z_od = self.Z_od - zo_cols @ y_dd
            self.Z_dd = self.Z_dd - z_cols @ y_dd

        self.eps_des[idx] += np.real(d_vec)
        return self.F

    def set_design_eps(self, target_eps_des: np.ndarray) -> np.ndarray:
        """Transition current state exactly to ``target_eps_des`` via minimal-rank Woodbury update."""
        target = np.asarray(target_eps_des, dtype=np.float64).ravel()
        diff = target - self.eps_des
        changed = np.nonzero(np.abs(diff) > 1e-14)[0]
        if changed.size == 0:
            return self.F
        return self.commit_update(changed, diff[changed])

    def eval_design_eps(self, candidate_eps_des: np.ndarray) -> np.ndarray:
        """Evaluate ANY candidate design (e.g., eroded/dilated mask) without mutating state."""
        cand = np.asarray(candidate_eps_des, dtype=np.float64).ravel()
        diff = cand - self.eps_des
        changed = np.nonzero(np.abs(diff) > 1e-14)[0]
        if changed.size == 0:
            return self.F.copy()
        return self.eval_update(changed, diff[changed])

    def output_gradients(self) -> np.ndarray:
        """Exact complex derivative dF / d(eps_p) for ALL design cells in O(N_out * N_des * N_inc).

        Returns array of shape ``(N_out, N_inc, N_des)``.
        """
        # dF[o, i] / d(eps_p) = +k0^2 * Z_od[o, p] * E_d[p, i]
        return self.k0_sq * np.einsum("op,pi->oip", self.Z_od, self.E_d)

    def solve_full_field_current(self) -> np.ndarray:
        """Compute full 2D electric field Ez(x, y) for visualization of the current design."""
        eps_full = self.tile_map.local_eps_to_full(self.eps_bg, self.eps_des)
        a_cur = build_tmz_system_matrix(self.grid, self.freq, eps_full, d_curl=self._d_curl)
        sol = spla.spsolve(a_cur, self._B)
        return sol.reshape(self.grid.nx, self.grid.ny) if self.n_inc == 1 else sol.reshape(self.grid.nx, self.grid.ny, self.n_inc)
