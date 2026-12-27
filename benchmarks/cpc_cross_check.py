"""Cross-check open-boundary CPML fields and reverse-reconstruction adjoint gradients.

Modes:
    native   -- run maxwell-mlx (Metal float32 FDTD + ReverseAdjointFDTD2D) and save JSON
    ceviche  -- run Ceviche (CPU complex128 FDFD + reverse-mode autodiff) and save JSON
    compare  -- compare archived native.json and ceviche.json without running solvers
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

# Common physical problem (normalized units: c0 = 1, eps0 = 1, mu0 = 1)
NX, NY = 80, 72
DX = 0.05
NPML_MLX = 16
NPML_CEV = 20
FREQ = 0.80  # wavelength = 1.25 = 25 cells
FWIDTH = 0.35
COURANT = 0.95
DT = COURANT * DX / math.sqrt(2.0)
N_STEPS = 1800  # long enough for fields inside design box to decay cleanly

# Design box strictly inside non-PML region of both solvers
BOX_X = slice(32, 46)  # 14 cells
BOX_Y = slice(29, 43)  # 14 cells

# Point source upstream of design box, monitor line downstream of design box
SRC_POS = (24, 36)
MON_X = 52
MON_Y = slice(26, 46)

EPS_BG = 1.0
EPS_DESIGN = 2.0


def build_eps() -> np.ndarray:
    eps = np.full((NX, NY), EPS_BG, dtype=np.float64)
    # Place a smooth-ish asymmetric dielectric block inside the design box
    eps[35:43, 32:40] = EPS_DESIGN
    eps[33:36, 36:41] = 1.6
    return eps


def build_monitor_weights() -> np.ndarray:
    """Smooth cosine-tapered linear monitor profile across MON_Y."""
    n = MON_Y.stop - MON_Y.start
    u = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    w = np.cos(0.5 * math.pi * u) ** 2
    return w / np.linalg.norm(w)


def _interior_slice() -> tuple[slice, slice]:
    pad = max(NPML_MLX, NPML_CEV) + 2
    return slice(pad, NX - pad), slice(pad, NY - pad)


def run_native(out_dir: Path) -> None:
    import mlx.core as mx

    from maxwell_mlx.core import GaussianPulse, LineDFTMonitor2D, PointSource2D, YeeGrid2D
    from maxwell_mlx.fdtd import (
        FDTD2D,
        ModeOverlapObjective,
        ReverseAdjointFDTD2D,
    )

    mx.set_default_device(mx.gpu)
    eps = build_eps()
    weights = build_monitor_weights()
    grid = YeeGrid2D(NX, NY, DX, courant=COURANT, npml_x=NPML_MLX, npml_y=NPML_MLX)
    if not math.isclose(grid.dt, DT, rel_tol=1e-12):
        raise ValueError(f"dt mismatch: {grid.dt} vs {DT}")

    pulse = GaussianPulse(f0=FREQ, fwidth=FWIDTH, cutoff_sigmas=5.0, amplitude=1.0)
    src = PointSource2D(SRC_POS[0], SRC_POS[1], pulse)

    # Compute exact DFT of the injected current Jz at FREQ on E-time instants
    t_e = (np.arange(N_STEPS, dtype=np.float64) + 0.5) * DT
    j_t = pulse.sample(t_e)
    j_hat = np.sum(j_t * np.exp(-2j * math.pi * FREQ * t_e)) * DT
    if abs(j_hat) < 1e-6:
        raise ValueError("Source spectrum too small at target frequency")

    # 1. Forward CPML DFT field solve
    dft = LineDFTMonitor2D("field", slice(None), slice(None), frequencies=np.array([FREQ]))
    sim = FDTD2D(grid, eps_r=eps, source_mode="current")
    res = sim.run(N_STEPS, sources=[src], dft_monitors=[dft])
    # Exact Yee current normalization:
    # In FDTD: Ez^{n+1} - Ez^n = dt/eps * (curl H - Jz^{n+1/2})
    # For exp(-i*w*t) vs exp(+i*w*t): DFT uses exp(-i*2*pi*f*t) matching Ceviche +i*w convention
    # Divide by j_hat * (dx*dy) so RHS matches delta/dx^2 = b_cev * (-i*w*mu0).
    # Keep field normalized by j_hat and include exact time-difference factor sin(pi*f*dt)/(pi*dt)
    sinc_corr = math.sin(math.pi * FREQ * DT) / (math.pi * FREQ * DT)
    # Ez_dft from FDTD monitor uses t = n*dt; align E(n+1) to t_e + 0.5*dt
    phase_align = np.exp(1j * math.pi * FREQ * DT)
    ez_fdtd = res.dft["field"][0] * phase_align / (j_hat * sinc_corr)
    # Also compute background-free (vacuum) field for reference & source sanity
    sim_bg = FDTD2D(grid, eps_r=np.ones_like(eps), source_mode="current")
    res_bg = sim_bg.run(
        N_STEPS,
        sources=[src],
        dft_monitors=[
            LineDFTMonitor2D("field", slice(None), slice(None), np.array([FREQ]))
        ],
    )
    ez_bg = res_bg.dft["field"][0] * phase_align / (j_hat * sinc_corr)

    # 2. Reverse-reconstruction adjoint gradient wrt eps_r inside design box
    obj = ModeOverlapObjective(
        x_slice=MON_X,
        y_slice=MON_Y,
        frequencies=np.array([FREQ]),
        mode_weights=weights[None, :],
        norm_powers=np.array([abs(j_hat * sinc_corr) ** 2], dtype=np.float64),
    )
    adj = ReverseAdjointFDTD2D(
        grid,
        design_slice=(BOX_X, BOX_Y),
        sources=[src],
        objective=obj,
        source_mode="current",
        checkpoint_every=0,
    )
    adj_res = adj.value_and_grad(eps, N_STEPS)

    # Extract tail energy fraction for truncation verification
    sx, sy = _interior_slice()
    payload = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "mlx": version("mlx"),
        "package": version("maxwell-mlx"),
        "device": str(mx.default_device()),
        "grid": [NX, NY],
        "dx": DX,
        "dt": DT,
        "n_steps": N_STEPS,
        "freq": FREQ,
        "npml_mlx": NPML_MLX,
        "interior_slice": [sx.start, sx.stop, sy.start, sy.stop],
        "design_box": [BOX_X.start, BOX_X.stop, BOX_Y.start, BOX_Y.stop],
        "j_hat_abs": float(abs(j_hat)),
        "ez_real": np.real(ez_fdtd[sx, sy]).tolist(),
        "ez_imag": np.imag(ez_fdtd[sx, sy]).tolist(),
        "ez_bg_real": np.real(ez_bg[sx, sy]).tolist(),
        "ez_bg_imag": np.imag(ez_bg[sx, sy]).tolist(),
        "objective": float(adj_res.objective),
        "grad_eps": np.asarray(adj_res.grad_eps_design, dtype=np.float64).tolist(),
        "forward_time_s": float(adj_res.forward_time_s),
        "adjoint_time_s": float(adj_res.adjoint_time_s),
        "boundary_bytes": int(adj_res.boundary_bytes),
        "naive_volume_bytes": int(adj_res.naive_volume_bytes),
        "final_ez_max": float(np.max(np.abs(adj_res.final_ez))),
    }
    (out_dir / "native.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    print(
        f"[native] saved {out_dir / 'native.json'} | J={adj_res.objective:.6e} | "
        f"boundary={adj_res.boundary_bytes/1024:.1f} KiB vs naive={adj_res.naive_volume_bytes/1024:.1f} KiB "
        f"({adj_res.naive_volume_bytes/max(adj_res.boundary_bytes,1):.2f}x)"
    )


def run_ceviche(out_dir: Path) -> None:
    import autograd.numpy as anp
    from ceviche import fdfd_ez, jacobian
    from ceviche.constants import C_0, MU_0

    eps = build_eps()
    weights = build_monitor_weights()
    # Pad domain with NPML_CEV outside the interior so interior coordinates match FDTD closely
    # Here we match grid size directly using NPML_CEV on the same NX x NY array,
    # and compare on the common interior slice outside max(NPML_MLX, NPML_CEV)+2.
    omega = 2.0 * math.pi * FREQ * C_0
    # In Ceviche with exp(+i*omega*t) convention:
    # (curl curl - omega^2 mu0 eps) Ez = -i omega mu0 Jz
    # In our FDTD (c0=eps0=mu0=1) with exp(-i*omega*t) DFT convention:
    # Take complex conjugate to match exp(-i*omega*t) <-> exp(+i*omega*t).
    # For unit point current Jz = 1 / (dx^2) in physical units, scale directly to match.
    source_arr = np.zeros((NX, NY), dtype=np.complex128)
    source_arr[SRC_POS[0], SRC_POS[1]] = 1.0

    # Because FDTD uses exp(-i*w*t) DFT and Ceviche uses exp(+i*w*t) harmonic convention,
    # conj(Ez_ceviche) aligns with Ez_fdtd with identical physical units up to scalar -i*omega*mu0/1.
    # Use the exact relation: b_fdtd = -i*w*Jz => Ez_fdtd = conj(Ez_cev_unit) * (-1j * (2*pi*FREQ))
    # Verify precisely via Jz amplitude on vacuum & total field.
    solver = fdfd_ez(omega, DX, eps, [NPML_CEV, NPML_CEV])
    # Ceviche expects current density Jz in A/m^2 where curl E = -i*w*mu0*H, curl H = i*w*eps*E + Jz
    # Passing source_arr / (i*w*mu0) produces RHS = -source_arr, i.e. (-curl^2 + k0^2 eps) Ez = source_arr.
    # With -i*omega*mu0 scaling on a unit point source (1.0), we match FDTD's -dt/eps * Jz:
    # FDTD steady-state: (-i*w)^2 eps Ez - lap(Ez) = -(-i*w) Jz = +i*w Jz.
    # Ceviche: (-lap - k0^2 eps) Ez = -i*w*mu0 Jz  => (lap + k0^2 eps) Ez = +i*w*mu0 Jz.
    # With c0 = 1 (units where omega_dimless = 2*pi*FREQ), Jz_cev = source_arr / (MU_0 * C_0).
    jz_cev = source_arr / (MU_0 * C_0)
    ez_tot = solver.solve(jz_cev)[2]

    solver_bg = fdfd_ez(omega, DX, np.ones_like(eps), [NPML_CEV, NPML_CEV])
    ez_bg = solver_bg.solve(jz_cev)[2]

    # Adjoint gradient of J = |sum_s w_s * Ez(MON_X, s)|^2 wrt eps_r inside BOX
    w_anp = anp.asarray(weights)

    def obj_fn(eps_var):
        solver.eps_r = eps_var
        ez = solver.solve(jz_cev)[2]
        # Conjugate matches FDTD exp(-i*w*t) DFT sign; |c|^2 is identical either way
        c = anp.sum(w_anp * ez[MON_X, MON_Y])
        return anp.abs(c) ** 2

    j0 = float(obj_fn(eps))
    grad_full = np.asarray(jacobian(obj_fn, mode="reverse")(eps), dtype=np.float64).reshape(NX, NY)
    grad_box = grad_full[BOX_X, BOX_Y]

    sx, sy = _interior_slice()
    payload = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "ceviche": version("ceviche"),
        "grid": [NX, NY],
        "dx": DX,
        "freq": FREQ,
        "npml_cev": NPML_CEV,
        "interior_slice": [sx.start, sx.stop, sy.start, sy.stop],
        "design_box": [BOX_X.start, BOX_X.stop, BOX_Y.start, BOX_Y.stop],
        "ez_real": np.real(ez_tot[sx, sy]).tolist(),
        "ez_imag": np.imag(ez_tot[sx, sy]).tolist(),
        "ez_bg_real": np.real(ez_bg[sx, sy]).tolist(),
        "ez_bg_imag": np.imag(ez_bg[sx, sy]).tolist(),
        "objective": j0,
        "grad_eps": grad_box.tolist(),
    }
    (out_dir / "ceviche.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    print(f"[ceviche] saved {out_dir / 'ceviche.json'} | J={j0:.6e}")


def _complex_field(data: dict, prefix: str = "ez") -> np.ndarray:
    return np.asarray(data[f"{prefix}_real"], dtype=np.float64) + 1j * np.asarray(
        data[f"{prefix}_imag"], dtype=np.float64
    )


def compare(out_dir: Path) -> dict:
    native = json.loads((out_dir / "native.json").read_text())
    cev = json.loads((out_dir / "ceviche.json").read_text())

    # Align convention between FDTD exp(-iwt) DFT and Ceviche FDFD solve.
    # Both share the same spatial phase sign (verified by vacuum field comparison);
    # compute a single global complex source-factor ratio alpha strictly on the
    # vacuum background field (no scatterer) to separate source phase offset from
    # true scattering, PML, and adjoint agreement.
    ez_n = _complex_field(native, "ez")
    ez_n_bg = _complex_field(native, "ez_bg")
    ez_c = _complex_field(cev, "ez")
    ez_c_bg = _complex_field(cev, "ez_bg")

    # Source normalization factor strictly from vacuum background (least squares scalar alpha)
    alpha = np.vdot(ez_c_bg, ez_n_bg) / np.vdot(ez_c_bg, ez_c_bg)
    ez_c_aligned = alpha * ez_c
    ez_c_bg_aligned = alpha * ez_c_bg

    # Scattered field = total - background (strictly tests dielectric scattering physics)
    scat_n = ez_n - ez_n_bg
    scat_c = ez_c_aligned - ez_c_bg_aligned

    bg_rel_l2 = float(np.linalg.norm(ez_n_bg - ez_c_bg_aligned) / np.linalg.norm(ez_c_bg_aligned))
    tot_rel_l2 = float(np.linalg.norm(ez_n - ez_c_aligned) / np.linalg.norm(ez_c_aligned))
    scat_rel_l2 = float(np.linalg.norm(scat_n - scat_c) / np.linalg.norm(scat_c))

    # Gradient comparison: exact scalar scale is |alpha|^2 from vacuum calibration
    grad_n = np.asarray(native["grad_eps"], dtype=np.float64)
    grad_c = np.asarray(cev["grad_eps"], dtype=np.float64) * (abs(alpha) ** 2)
    j_n = float(native["objective"])
    j_c = float(cev["objective"]) * (abs(alpha) ** 2)

    dot = float(np.sum(grad_n * grad_c))
    norm_n = float(np.linalg.norm(grad_n))
    norm_c = float(np.linalg.norm(grad_c))
    cos_sim = dot / (norm_n * norm_c)
    grad_rel_l2 = float(np.linalg.norm(grad_n - grad_c) / norm_c)
    grad_scale_ratio = float(norm_n / norm_c)
    obj_rel_err = float(abs(j_n - j_c) / abs(j_c))

    result = {
        "vacuum_source_scale_abs": float(abs(alpha)),
        "vacuum_source_scale_angle_rad": float(np.angle(alpha)),
        "vacuum_field_rel_l2": bg_rel_l2,
        "total_field_rel_l2": tot_rel_l2,
        "scattered_field_rel_l2": scat_rel_l2,
        "objective_native": j_n,
        "objective_ceviche_scaled": j_c,
        "objective_rel_err": obj_rel_err,
        "grad_cosine_similarity": cos_sim,
        "grad_rel_l2": grad_rel_l2,
        "grad_norm_ratio": grad_scale_ratio,
        "boundary_bytes": native["boundary_bytes"],
        "naive_volume_bytes": native["naive_volume_bytes"],
        "memory_reduction_ratio": float(
            native["naive_volume_bytes"] / max(native["boundary_bytes"], 1)
        ),
        "final_ez_max": native["final_ez_max"],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["native", "ceviche", "compare"])
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "native":
        run_native(args.out_dir)
    elif args.mode == "ceviche":
        run_ceviche(args.out_dir)
    else:
        res = compare(args.out_dir)
        (args.out_dir / "summary.json").write_text(json.dumps(res, indent=2, allow_nan=False))
        print(json.dumps(res, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
