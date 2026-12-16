"""Rigorous Phase 2 tests: reverse-reconstruction adjoint vs central finite differences & filters."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from maxwell_mlx.core import GaussianPulse, PointSource2D, YeeGrid2D, solve_tmz_slab_mode
from maxwell_mlx.fdtd import ModeOverlapObjective, ReverseAdjointFDTD2D
from maxwell_mlx.opt import build_conic_kernel, density_to_eps


def test_reverse_adjoint_matches_central_finite_differences():
    """Verify exact gradient agreement (< 1e-3 relative error) across random design pixels."""
    grid = YeeGrid2D(nx=64, ny=64, dx=0.05, courant=0.95, npml_x=12, npml_y=12)
    design_slice = (slice(24, 40), slice(24, 40))

    # Non-uniform dielectric design region to stress-test spatial gradients
    rng = np.random.default_rng(42)
    eps = np.ones((grid.nx, grid.ny), dtype=np.float64)
    eps[design_slice] = 1.5 + 3.0 * rng.random((16, 16))

    pulse = GaussianPulse(f0=0.8, fwidth=0.5)
    sources = [PointSource2D(18, 32, pulse)]
    freqs = np.array([0.7, 0.85], dtype=np.float64)
    mon_y = slice(26, 38)
    # Complex non-uniform mode weights to verify full complex chain rule
    w_mode = np.linspace(0.5, 1.5, 12) * np.exp(1j * np.linspace(-0.4, 0.7, 12))
    obj = ModeOverlapObjective(
        x_slice=46,
        y_slice=mon_y,
        frequencies=freqs,
        mode_weights=w_mode,
        freq_weights=np.array([0.4, 0.6]),
    )

    n_steps = 220
    engine = ReverseAdjointFDTD2D(grid, design_slice, sources, obj)
    res = engine.value_and_grad(eps, n_steps=n_steps)
    assert res.objective > 1e-8
    assert res.boundary_bytes < res.naive_volume_bytes

    # 1. Single-pixel central finite differences (delta=5e-2 avoids float32 cancellation)
    test_coords = [(0, 0), (0, 15), (15, 0), (15, 15), (7, 8), (11, 5)]
    delta = 5e-2
    adj_vals = []
    fd_vals = []
    x0, y0 = design_slice[0].start, design_slice[1].start

    for di, dj in test_coords:
        eps_p = eps.copy()
        eps_m = eps.copy()
        eps_p[x0 + di, y0 + dj] += delta
        eps_m[x0 + di, y0 + dj] -= delta
        jp = engine.value_and_grad(eps_p, n_steps=n_steps).objective
        jm = engine.value_and_grad(eps_m, n_steps=n_steps).objective
        fd_vals.append((jp - jm) / (2.0 * delta))
        adj_vals.append(res.grad_eps_design[di, dj])

    adj_arr = np.array(adj_vals)
    fd_arr = np.array(fd_vals)
    rel_err = np.linalg.norm(adj_arr - fd_arr) / np.linalg.norm(fd_arr)
    assert rel_err < 1e-3, (
        f"Reverse-reconstruction adjoint vs FD relative error {rel_err:.3e} >= 1e-3\n"
        f"adj={adj_arr}\nfd ={fd_arr}"
    )

    # 2. Full-region directional derivative along normalized gradient (max SNR, tight tolerance)
    direction = res.grad_eps_design / np.linalg.norm(res.grad_eps_design)
    delta_dir = 1e-1
    eps_p = eps.copy()
    eps_m = eps.copy()
    eps_p[design_slice] += delta_dir * direction
    eps_m[design_slice] -= delta_dir * direction
    fd_dir = (
        engine.value_and_grad(eps_p, n_steps=n_steps).objective
        - engine.value_and_grad(eps_m, n_steps=n_steps).objective
    ) / (2.0 * delta_dir)
    adj_dir = float(np.sum(res.grad_eps_design * direction))
    assert abs(adj_dir - fd_dir) / abs(fd_dir) < 5e-4


def test_reverse_adjoint_matches_full_tape_mlx_grad():
    """Verify exact pixel-by-pixel agreement (< 1e-5) with naive full-tape MLX autodiff."""
    from maxwell_mlx.core import build_cpml_2d
    from maxwell_mlx.fdtd.solver2d import _step_tmz_cpml

    grid = YeeGrid2D(nx=44, ny=44, dx=0.05, courant=0.95, npml_x=10, npml_y=10)
    ds = (slice(16, 28), slice(16, 28))
    rng = np.random.default_rng(123)
    eps_np = np.ones((44, 44), dtype=np.float64)
    eps_np[ds] = 1.5 + 2.5 * rng.random((12, 12))

    pulse = GaussianPulse(f0=0.8, fwidth=0.6)
    sources = [PointSource2D(13, 22, pulse)]
    freq = np.array([0.8])
    w_mode = np.linspace(0.5, 1.2, 8)
    obj = ModeOverlapObjective(31, slice(18, 26), freq, w_mode)
    n_steps = 80

    eng = ReverseAdjointFDTD2D(grid, ds, sources, obj)
    res_rev = eng.value_and_grad(eps_np, n_steps=n_steps)

    # Full-tape MLX autodiff reference
    dt = float(grid.dt)
    inv_dx = float(1.0 / grid.dx)
    inv_dy = float(1.0 / grid.dy)
    c = build_cpml_2d(grid)
    ca_ez = mx.ones((42, 42), dtype=mx.float32)
    ch_x = mx.full((43, 44), dt, dtype=mx.float32)
    ch_y = mx.full((44, 43), dt, dtype=mx.float32)
    times = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt
    wave = mx.array((pulse.sample(times) * dt).astype(np.float32))
    t_arr = np.arange(n_steps, dtype=np.float64) * dt
    cos_t = mx.array((np.cos(2.0 * np.pi * freq[0] * t_arr) * dt).astype(np.float32))
    sin_t = mx.array((-np.sin(2.0 * np.pi * freq[0] * t_arr) * dt).astype(np.float32))
    w_mx = mx.array(w_mode.astype(np.float32))

    def forward_loss(eps_des: mx.array) -> mx.array:
        eps_grid = mx.ones((44, 44), dtype=mx.float32).at[ds].add(eps_des - 1.0)
        cb_ez = dt / eps_grid[1:-1, 1:-1]
        ez = mx.zeros((44, 44), dtype=mx.float32)
        hx = mx.zeros((44, 43), dtype=mx.float32)
        hy = mx.zeros((43, 44), dtype=mx.float32)
        psi_hx_y = mx.zeros_like(hx)
        psi_hy_x = mx.zeros_like(hy)
        psi_ez_x = mx.zeros((42, 42), dtype=mx.float32)
        psi_ez_y = mx.zeros((42, 42), dtype=mx.float32)
        re = mx.zeros((8,), dtype=mx.float32)
        im = mx.zeros((8,), dtype=mx.float32)
        for s in range(n_steps):
            ez, hx, hy, psi_hx_y, psi_hy_x, psi_ez_x, psi_ez_y = _step_tmz_cpml(
                ez, hx, hy, psi_hx_y, psi_hy_x, psi_ez_x, psi_ez_y,
                ca_ez, cb_ez, ch_x, ch_y,
                c.b_ex, c.a_ex, c.inv_k_ex, c.b_ey, c.a_ey, c.inv_k_ey,
                c.b_hx, c.a_hx, c.inv_k_hx, c.b_hy, c.a_hy, c.inv_k_hy,
                inv_dx, inv_dy,
            )
            ez = ez.at[13, 22].add(wave[s])
            line = ez[31, 18:26]
            re = re + cos_t[s] * line
            im = im + sin_t[s] * line
        ov_re = mx.sum(w_mx * re)
        ov_im = mx.sum(w_mx * im)
        return ov_re * ov_re + ov_im * ov_im

    val_tape, grad_tape = mx.value_and_grad(forward_loss)(mx.array(eps_np[ds].astype(np.float32)))
    mx.eval(val_tape, grad_tape)

    assert np.isclose(res_rev.objective, float(val_tape.item()), rtol=1e-5)
    g_tape = np.array(grad_tape, dtype=np.float64)
    rel_err = np.linalg.norm(res_rev.grad_eps_design - g_tape) / np.linalg.norm(g_tape)
    assert rel_err < 1e-5, f"Reverse adjoint vs full-tape mx.grad error {rel_err:.3e} >= 1e-5"


def test_filter_and_projection_chain_rule():
    """Verify MLX autodiff through conic filter + tanh projection matches finite differences."""
    rng = np.random.default_rng(7)
    rho0 = rng.random((12, 12)).astype(np.float32)
    kernel = build_conic_kernel(2.5)
    weights_np = rng.standard_normal((12, 12)).astype(np.float32)
    weights = mx.array(weights_np)

    def f(r):
        eps = density_to_eps(r, 1.0, 11.7, kernel=kernel, beta=6.0, eta=0.5)
        return mx.sum(eps * weights)

    _, grad_mlx = mx.value_and_grad(f)(mx.array(rho0))
    mx.eval(grad_mlx)
    g_mlx = np.array(grad_mlx, dtype=np.float64)

    # Rebuild the conic filter independently. Subtracting two float32
    # reductions at h=1e-3 can lose enough digits to fail on the CPU.
    x, y = np.mgrid[-2:3, -2:3]
    conic = np.maximum(2.5 - np.hypot(x, y), 0.0)
    conic /= conic.sum()

    def reference(r):
        padded = np.pad(np.clip(r, 0.0, 1.0), 2, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, conic.shape)
        smooth = np.einsum("ijxy,xy->ij", windows, conic)
        projected = 0.5 + 0.5 * np.tanh(6.0 * (smooth - 0.5)) / np.tanh(3.0)
        return np.sum((1.0 + 10.7 * projected) * weights_np)

    h = 1e-5
    fd = np.empty_like(g_mlx)
    for ij in np.ndindex(rho0.shape):
        rp, rm = rho0.astype(np.float64), rho0.astype(np.float64)
        rp[ij] += h
        rm[ij] -= h
        fd[ij] = (reference(rp) - reference(rm)) / (2 * h)
    np.testing.assert_allclose(g_mlx, fd, rtol=1e-4, atol=2e-5)


def test_slab_mode_solver_guided_index():
    """Verify 1D TMz slab mode effective index lies strictly between n_clad and n_core."""
    dx = 0.04
    n = 60
    eps_1d = np.ones(n, dtype=np.float64)
    eps_1d[25:35] = 8.0  # 0.40 um core with n_core = sqrt(8) ~= 2.828
    n_eff, prof = solve_tmz_slab_mode(eps_1d, dx=dx, freq=1.0 / 1.55, mode_index=0)
    assert 1.0 < n_eff < np.sqrt(8.0)
    assert np.isclose(np.linalg.norm(prof), 1.0, rtol=1e-6)
    # Fundamental mode must be symmetric and peak inside the core
    assert 25 <= int(np.argmax(prof)) < 35
    np.testing.assert_allclose(prof, prof[::-1], atol=1e-6)


def test_reverse_adjoint_internal_sources_and_validation():
    """Verify exact gradient for internal Point/Line sources (both modes) and rejection of invalid configs."""
    import pytest
    from maxwell_mlx.core import LineSource2D, UnidirectionalModeSource2D

    grid = YeeGrid2D(nx=48, ny=48, dx=0.05, courant=0.95, npml_x=8, npml_y=8)
    box = (slice(18, 30), slice(18, 30))
    eps = np.ones((48, 48), dtype=np.float64)
    eps[box] = 2.0
    obj = ModeOverlapObjective(34, slice(20, 28), np.array([0.85]), np.ones(8))
    pulse = GaussianPulse(f0=0.85, fwidth=0.65)
    n_steps = 140
    delta = 2e-2

    # 1. Internal PointSource2D at (24, 24) inside design_slice matches central FD in both modes
    for mode in ("current", "additive"):
        eng = ReverseAdjointFDTD2D(grid, box, [PointSource2D(24, 24, pulse)], obj, source_mode=mode)
        res = eng.value_and_grad(eps, n_steps)
        adj = float(res.grad_eps_design[6, 6])
        ep_p, ep_m = eps.copy(), eps.copy()
        ep_p[24, 24] += delta
        ep_m[24, 24] -= delta
        fd = (eng.value_and_grad(ep_p, n_steps).objective - eng.value_and_grad(ep_m, n_steps).objective) / (2 * delta)
        assert abs(adj - fd) / abs(fd) < 5e-4, f"Internal point source [{mode}] adj={adj} vs fd={fd}"

    # 2. Partially overlapping LineSource2D spanning x=15..22 (crosses box boundary x=18)
    line_src = [LineSource2D(slice(15, 22), 24, pulse)]
    eng_line = ReverseAdjointFDTD2D(grid, box, line_src, obj, source_mode="current")
    res_line = eng_line.value_and_grad(eps, n_steps)
    adj_line = float(res_line.grad_eps_design[2, 6])  # grid (20, 24), on the overlapping source line
    ep_p, ep_m = eps.copy(), eps.copy()
    ep_p[20, 24] += delta
    ep_m[20, 24] -= delta
    fd_line = (
        eng_line.value_and_grad(ep_p, n_steps).objective - eng_line.value_and_grad(ep_m, n_steps).objective
    ) / (2 * delta)
    assert abs(adj_line - fd_line) / abs(fd_line) < 5e-4

    # 3. Reject overlapping UnidirectionalModeSource2D, outer PEC source, and CFL-violating eps
    uni_inside = UnidirectionalModeSource2D(ix=20, y_slice=slice(20, 28), waveform=pulse, profile=np.ones(8), n_eff=1.5)
    with pytest.raises(ValueError, match="UnidirectionalModeSource2D"):
        ReverseAdjointFDTD2D(grid, box, [uni_inside], obj)

    with pytest.raises(ValueError, match="PEC"):
        ReverseAdjointFDTD2D(grid, box, [PointSource2D(0, 24, pulse)], obj)

    eng_ok = ReverseAdjointFDTD2D(grid, box, [PointSource2D(14, 24, pulse)], obj)
    with pytest.raises(ValueError, match="CFL"):
        eng_ok.value_and_grad(np.full((48, 48), 0.25), n_steps)
