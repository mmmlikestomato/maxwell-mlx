"""Rigorous Phase 3 tests: PNGF exactness (< 1e-10 vs full FDFD), exact gradients & SVG/GDSII export."""

from __future__ import annotations

import struct

import numpy as np

from maxwell_mlx.pngf import (
    DesignTileMap,
    FDFDGrid2D,
    PNGFEngine2D,
    run_pngf_dbs,
    solve_tmz_fdfd,
)
from maxwell_mlx.viz import export_layout_gds, export_layout_svg


def _make_small_test_system():
    grid = FDFDGrid2D(nx=48, ny=40, dx=0.05, npml_x=10, npml_y=10)
    freq = 1.0 / 1.55
    eps_bg = np.ones((grid.nx, grid.ny), dtype=np.float64)
    eps_bg[:, 18:22] = 6.0  # background waveguide

    tmap = DesignTileMap.from_region(grid, slice(18, 30), slice(14, 26), tile_size=2)  # 6x6 tiles = 144 cells

    src = np.zeros((grid.nx, grid.ny), dtype=np.complex128)
    src[12, 18:22] = 1.0

    # Two distinct complex output monitors
    m1 = np.zeros((grid.nx, grid.ny), dtype=np.complex128)
    m1[35, 16:20] = np.array([0.5, 1.0, 1.0, 0.5]) * np.exp(0.2j)
    m2 = np.zeros((grid.nx, grid.ny), dtype=np.complex128)
    m2[35, 20:24] = np.array([0.5, 1.0, 1.0, 0.5]) * np.exp(-0.3j)
    monitors = np.stack([m1.ravel(), m2.ravel()], axis=1)

    engine = PNGFEngine2D(grid, freq, eps_bg, tmap, src, monitors)
    return grid, freq, eps_bg, tmap, src, monitors, engine


def test_pngf_woodbury_matches_full_fdfd_to_machine_precision():
    """Verify rank-1, rank-M trial, commit, and arbitrary dense updates match full FDFD (< 1e-10)."""
    grid, freq, eps_bg, tmap, src, monitors, engine = _make_small_test_system()
    rng = np.random.default_rng(101)

    def ref_outputs(local_eps: np.ndarray) -> np.ndarray:
        eps_full = tmap.local_eps_to_full(eps_bg, local_eps)
        ez = solve_tmz_fdfd(grid, freq, eps_full, src)
        return monitors.T @ ez.ravel()[:, None]

    # 1. Background state check
    np.testing.assert_allclose(engine.F, ref_outputs(engine.eps_des), rtol=1e-11, atol=1e-12)

    # 2. Rank-1 trial + commit
    idx1 = np.array([17])
    d1 = np.array([5.5])
    f_trial1 = engine.eval_update(idx1, d1)
    eps_expected = engine.eps_des.copy()
    eps_expected[idx1] += d1
    np.testing.assert_allclose(f_trial1, ref_outputs(eps_expected), rtol=1e-11, atol=1e-12)
    f_commit1 = engine.commit_update(idx1, d1)
    np.testing.assert_allclose(f_commit1, f_trial1, rtol=1e-12, atol=1e-13)

    # 3. Rank-8 tile-pair update (trial + commit)
    idx_m = np.concatenate([tmap.tile_to_local[5], tmap.tile_to_local[14]])
    dm = rng.uniform(-3.0, 4.0, size=idx_m.size)
    f_trial_m = engine.eval_update(idx_m, dm)
    eps_expected[idx_m] += dm
    np.testing.assert_allclose(f_trial_m, ref_outputs(eps_expected), rtol=1e-10, atol=1e-12)
    engine.commit_update(idx_m, dm)

    # 4. Non-mutating arbitrary dense geometry evaluation (e.g. eroded/dilated variant)
    eps_cand = 1.0 + 7.0 * rng.integers(0, 2, size=tmap.n_cells_des).astype(np.float64)
    f_cand = engine.eval_design_eps(eps_cand)
    np.testing.assert_allclose(f_cand, ref_outputs(eps_cand), rtol=1e-10, atol=1e-12)
    # Confirm state was NOT mutated
    np.testing.assert_allclose(engine.F, ref_outputs(eps_expected), rtol=1e-10, atol=1e-12)


def test_pngf_free_adjoint_gradients_match_central_fd():
    """Verify exact O(N_des) gradient dF/d(eps_p) matches float64 central FD (< 1e-7)."""
    grid, freq, eps_bg, tmap, src, monitors, engine = _make_small_test_system()
    rng = np.random.default_rng(7)
    eps_rand = 1.5 + 5.0 * rng.random(tmap.n_cells_des)
    engine.set_design_eps(eps_rand)

    grad_pngf = engine.output_gradients()[:, 0, :]  # (2, N_des)
    delta = 1e-6

    for p in [0, 23, 71, tmap.n_cells_des - 1]:
        fp = engine.eval_update(np.array([p]), np.array([delta]))[:, 0]
        fm = engine.eval_update(np.array([p]), np.array([-delta]))[:, 0]
        fd = (fp - fm) / (2.0 * delta)
        rel_err = np.linalg.norm(grad_pngf[:, p] - fd) / np.linalg.norm(fd)
        assert rel_err < 1e-7, f"PNGF gradient mismatch at p={p}: rel_err={rel_err:.3e}"


def test_pngf_robust_dbs_and_svg_gds_export(tmp_path):
    """Smoke-test robust Min-Max DBS and verify exported SVG & binary GDSII v6.0 files."""
    _, _, _, _, _, _, engine = _make_small_test_system()

    def fom(f_mat: np.ndarray) -> float:
        p1, p2 = float(abs(f_mat[0, 0]) ** 2), float(abs(f_mat[1, 0]) ** 2)
        return p1 + p2 - abs(p1 - p2)

    res = run_pngf_dbs(
        engine,
        fom,
        eps_clad=1.0,
        eps_core=8.0,
        symmetry_y=True,
        robust_bias_cells=1,
        max_sweeps=2,
    )
    assert res.n_evals > 10
    assert res.best_f_ero is not None and res.best_f_dil is not None

    svg_path = export_layout_svg(res.best_tiles, tmp_path / "test_device.svg", dx=0.08)
    svg_text = svg_path.read_text(encoding="utf-8")
    assert "<svg" in svg_text and "<rect" in svg_text

    gds_path = export_layout_gds(res.best_tiles, tmp_path / "test_device.gds", dx_um=0.08)
    raw = gds_path.read_bytes()
    # GDSII v6.0 starts with HEADER (0x0006, 0x0002, 0x0258) and ends with ENDLIB (0x0004, 0x0400)
    assert struct.unpack(">HHH", raw[:6]) == (6, 0x0002, 600)
    assert struct.unpack(">HH", raw[-4:]) == (4, 0x0400)
