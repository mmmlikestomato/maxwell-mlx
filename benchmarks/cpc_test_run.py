"""Official CPC Program Library one-command Test Run for maxwell-mlx.

Runs fast, deterministic verification checks across all three core modules:
  1. FDTD2D (TMz CPML + TilePlan Metal kernel parity)
  2. ReverseAdjointFDTD2D (boundary-reconstruction gradient vs central FD)
  3. PNGFEngine2D (Woodbury rank-8 update vs full sparse FDFD solve)
  4. extrapolate_dft (Matrix Pencil late-time DFT vs exact infinite sum)

Usage:
    python -I benchmarks/cpc_test_run.py [--device gpu|cpu] [--write-ref PATH] [--check-ref PATH]
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import numpy as np

from maxwell_mlx.core import (
    GaussianPulse,
    PointProbe2D,
    PointSource2D,
    YeeGrid2D,
)
from maxwell_mlx.extrap import extrapolate_dft
from maxwell_mlx.fdtd import FDTD2D, ModeOverlapObjective, ReverseAdjointFDTD2D
from maxwell_mlx.pngf import DesignTileMap, FDFDGrid2D, PNGFEngine2D, solve_tmz_fdfd


def check_fdtd_and_tiled(device: str) -> dict:
    """PEC TM11 cavity eigenfrequency & CPML TilePlan parity."""
    # 1. PEC cavity TM11 analytical check
    res = 20
    eps = 2.25
    f11_exact = math.hypot(1 / 3, 1 / 2) / (2 * math.sqrt(eps))
    grid = YeeGrid2D(3 * res + 1, 2 * res + 1, 1 / res, courant=math.sqrt(0.5), npml_x=0, npml_y=0)
    center = (grid.nx // 2, grid.ny // 2)
    stop = 180.0
    start = 60.0
    n_steps = round(stop / grid.dt)
    result = FDTD2D(grid, eps_r=eps).run(
        n_steps,
        sources=[PointSource2D(*center, GaussianPulse(f11_exact, 0.25))],
        probes=[PointProbe2D("c", *center)],
    )
    sig = np.asarray(result.probes["c"][round(start / grid.dt) :], dtype=np.float64)
    n_fft = 2**17
    freqs = np.fft.rfftfreq(n_fft, grid.dt)
    spec = np.abs(np.fft.rfft(sig * np.hanning(sig.size), n=n_fft))
    band = np.flatnonzero((freqs > 0.8 * f11_exact) & (freqs < 1.2 * f11_exact))
    idx = band[np.argmax(spec[band])]
    a, b, c = np.log(spec[idx - 1 : idx + 2])
    f11_meas = float((idx + 0.5 * (a - c) / (a - 2 * b + c)) / (n_fft * grid.dt))
    f11_rel_err = abs(f11_meas - f11_exact) / f11_exact
    assert f11_rel_err < 5e-4, f"TM11 error too large: {f11_rel_err}"

    # 2. CPML TilePlan parity (Metal GPU only)
    tiled_rel_l2 = 0.0
    if device == "gpu":
        from maxwell_mlx.fdtd.tiled import TilePlan

        p_grid = YeeGrid2D(96, 80, 1.0, courant=0.95, npml_x=12, npml_y=12)
        sim = FDTD2D(p_grid, eps_r=1.0, source_mode="current")
        pulse = GaussianPulse(0.06, 0.03)
        t_e = (np.arange(256, dtype=np.float64) + 0.5) * p_grid.dt
        wave = pulse.sample(t_e).astype(np.float32)

        class _W:
            def sample(self, times):
                return wave

        ref_ez = sim.run(256, [PointSource2D(48, 40, _W())]).final_fields["Ez"]
        plan = TilePlan(sim, (48, 40))
        ez_t, _, _ = plan(mx.array((-np.float32(p_grid.dt) * wave)[:, None]))
        mx.eval(ez_t)
        ez_tiled = np.asarray(ez_t[0])
        tiled_rel_l2 = float(np.linalg.norm(ez_tiled - ref_ez) / np.linalg.norm(ref_ez))
        assert tiled_rel_l2 < 1e-5, f"TilePlan parity error too large: {tiled_rel_l2}"

    return {
        "tm11_exact": f11_exact,
        "tm11_measured": f11_meas,
        "tm11_rel_err": f11_rel_err,
        "cpml_tiled_rel_l2": tiled_rel_l2,
    }


def check_reverse_adjoint() -> dict:
    """Boundary-reconstruction adjoint gradient vs central finite difference."""
    grid = YeeGrid2D(48, 40, 0.1, courant=0.95, npml_x=8, npml_y=8)
    eps = np.ones((48, 40), dtype=np.float64)
    eps[20:28, 16:24] = 2.0
    src = PointSource2D(14, 20, GaussianPulse(0.5, 0.25))
    obj = ModeOverlapObjective(
        x_slice=33,
        y_slice=slice(14, 26),
        frequencies=np.array([0.5]),
        mode_weights=np.ones((1, 12), dtype=np.float64) / math.sqrt(12.0),
    )
    adj = ReverseAdjointFDTD2D(
        grid,
        design_slice=(slice(20, 28), slice(16, 24)),
        sources=[src],
        objective=obj,
        source_mode="current",
    )
    res = adj.value_and_grad(eps, 240)
    rng = np.random.default_rng(42)
    direction = rng.standard_normal((8, 8))
    direction /= np.linalg.norm(direction)
    h = 5e-3
    eps_p = eps.copy()
    eps_m = eps.copy()
    eps_p[20:28, 16:24] += h * direction
    eps_m[20:28, 16:24] -= h * direction
    jp = adj.value_and_grad(eps_p, 240).objective
    jm = adj.value_and_grad(eps_m, 240).objective
    fd_dir = (jp - jm) / (2.0 * h)
    adj_dir = float(np.sum(res.grad_eps_design * direction))
    rel_err = abs(adj_dir - fd_dir) / max(abs(fd_dir), 1e-12)
    assert rel_err < 1e-2, f"Adjoint directional FD error too large: {rel_err}"
    return {
        "objective": float(res.objective),
        "adj_directional": adj_dir,
        "fd_directional": float(fd_dir),
        "directional_rel_err": float(rel_err),
        "memory_compression": float(res.naive_volume_bytes / max(res.boundary_bytes, 1)),
    }


def check_pngf() -> dict:
    """PNGF Woodbury rank-8 trial vs fresh sparse FDFD solve."""
    grid = FDFDGrid2D(36, 28, 0.1, npml_x=8, npml_y=8)
    freq = 0.5
    eps_bg = np.ones((36, 28), dtype=np.float64)
    src = np.zeros((36, 28), dtype=np.complex128)
    src[10, 14] = 1.0 / (grid.dx**2)
    tile_map = DesignTileMap.from_region(grid, slice(16, 22), slice(11, 17), tile_size=1)
    out_mask = np.zeros((36, 28), dtype=bool)
    out_mask[25, 11:17] = True
    out_idx = np.flatnonzero(out_mask.ravel())
    monitors = np.zeros((grid.n_cells, out_idx.size), dtype=np.complex128)
    for k, fi in enumerate(out_idx):
        monitors[fi, k] = 1.0

    engine = PNGFEngine2D(grid, freq, eps_bg, tile_map, src, monitors)
    local_idx = np.array([0, 3, 7, 12, 18, 22, 29, 34], dtype=np.int64)
    delta_eps = np.full(local_idx.size, 1.5, dtype=np.float64)
    f_pngf = np.asarray(engine.eval_update(local_idx, delta_eps))[:, 0]

    eps_pert = eps_bg.copy()
    flat_eps = eps_pert.ravel()
    flat_eps[tile_map.cell_flat_indices[local_idx]] += delta_eps
    ez_full = solve_tmz_fdfd(grid, freq, eps_pert, src)
    f_full = ez_full.ravel()[out_idx]
    rel_err = float(np.linalg.norm(f_pngf - f_full) / np.linalg.norm(f_full))
    assert rel_err < 1e-10, f"PNGF Woodbury error too large: {rel_err}"
    return {"woodbury_rank8_rel_err": rel_err}


def check_extrap() -> dict:
    """Matrix Pencil late-time DFT extrapolation vs exact infinite sum."""
    dt = 0.05
    n_total = 400
    t = np.arange(n_total, dtype=np.float64) * dt
    alpha = 0.02
    omega0 = 2.0 * math.pi * 0.45
    y = np.exp(-alpha * t) * np.cos(omega0 * t)
    probe_f = 0.46
    w = 2.0 * math.pi * probe_f

    # Exact infinite discrete sum of exp((-alpha +- j*omega0)*n*dt) * exp(-j*w*n*dt) * dt
    lam_p = np.exp((-alpha + 1j * omega0) * dt)
    lam_m = np.exp((-alpha - 1j * omega0) * dt)
    z = np.exp(-1j * w * dt)
    exact = 0.5 * dt * (1.0 / (1.0 - lam_p * z) + 1.0 / (1.0 - lam_m * z))

    res = extrapolate_dft(y, dt, np.array([probe_f]), window_start_frac=0.25, max_poles=4)
    ext_val = res.dft_completed[0, 0]
    trunc = np.sum(y * np.exp(-1j * w * t)) * dt
    err_ext = float(abs(ext_val - exact) / abs(exact))
    err_trunc = float(abs(trunc - exact) / abs(exact))
    assert res.used_extrapolation and err_ext < 1e-4, f"Extrap error too large: {err_ext}"
    return {
        "truncated_rel_err": err_trunc,
        "extrapolated_rel_err": err_ext,
        "retained_rank": int(res.retained_rank),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--write-ref", type=Path, default=None)
    parser.add_argument("--check-ref", type=Path, default=None)
    args = parser.parse_args()

    mx.set_default_device(mx.gpu if args.device == "gpu" else mx.cpu)
    t0 = time.perf_counter()
    report = {
        "package_version": version("maxwell-mlx"),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "mlx": version("mlx"),
        "device": str(mx.default_device()),
        "fdtd": check_fdtd_and_tiled(args.device),
        "adjoint": check_reverse_adjoint(),
        "pngf": check_pngf(),
        "extrap": check_extrap(),
    }
    report["elapsed_s"] = round(time.perf_counter() - t0, 3)

    if args.write_ref is not None:
        args.write_ref.parent.mkdir(parents=True, exist_ok=True)
        args.write_ref.write_text(json.dumps(report, indent=2, allow_nan=False))

    if args.check_ref is not None:
        ref = json.loads(args.check_ref.read_text())
        assert abs(report["fdtd"]["tm11_measured"] - ref["fdtd"]["tm11_measured"]) < 1e-6
        assert abs(report["adjoint"]["objective"] - ref["adjoint"]["objective"]) / ref["adjoint"]["objective"] < 1e-4
        assert report["pngf"]["woodbury_rank8_rel_err"] < 1e-10
        assert report["extrap"]["extrapolated_rel_err"] < 1e-4

    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"CPC TEST RUN PASSED in {report['elapsed_s']:.2f} s on {report['device']}")


if __name__ == "__main__":
    main()
