"""Rigorous Phase 1 physics validation tests for MLX 2D FDTD (TMz & TEz)."""

from __future__ import annotations

import math

import numpy as np

from maxwell_mlx.core import (
    CPMLParams,
    GaussianPulse,
    LineDFTMonitor2D,
    PointProbe2D,
    PointSource2D,
    YeeGrid2D,
)
from maxwell_mlx.fdtd import FDTD2D


def _measure_cpml_reflection_db(polarization: str, npml: int = 16) -> float:
    """Measure peak CPML reflection against an oversized reflection-free reference grid."""
    dx = 0.05
    n_test = 101
    n_ref = 341
    c_test = n_test // 2
    c_ref = n_ref // 2
    # Place probe 3 cells inside the right PML boundary
    offset_x = (n_test - 1 - npml - 3) - c_test
    offset_y = 7

    pulse = GaussianPulse(f0=1.0, fwidth=0.6, amplitude=1.0)
    n_steps = 300

    g_test = YeeGrid2D(nx=n_test, ny=n_test, dx=dx, courant=0.95, npml_x=npml, npml_y=npml)
    g_ref = YeeGrid2D(nx=n_ref, ny=n_ref, dx=dx, courant=0.95, npml_x=npml, npml_y=npml)

    res_test = FDTD2D(g_test, polarization=polarization, cpml_params=CPMLParams()).run(
        n_steps=n_steps,
        sources=[PointSource2D(c_test, c_test, pulse)],
        probes=[PointProbe2D("p", c_test + offset_x, c_test + offset_y)],
    )
    res_ref = FDTD2D(g_ref, polarization=polarization, cpml_params=CPMLParams()).run(
        n_steps=n_steps,
        sources=[PointSource2D(c_ref, c_ref, pulse)],
        probes=[PointProbe2D("p", c_ref + offset_x, c_ref + offset_y)],
    )

    sig_test = res_test.probes["p"]
    sig_ref = res_ref.probes["p"]
    peak_ref = float(np.max(np.abs(sig_ref)))
    peak_err = float(np.max(np.abs(sig_test - sig_ref)))
    assert peak_ref > 1e-4, "Reference wave did not reach probe."
    return 20.0 * math.log10(max(peak_err, 1e-15) / peak_ref)


def test_cpml_reflection_tmz_below_minus_60db():
    refl_db = _measure_cpml_reflection_db("TMz", npml=16)
    assert refl_db < -60.0, f"TMz CPML reflection too high: {refl_db:.2f} dB (expected < -60 dB)"


def test_cpml_reflection_tez_below_minus_60db():
    refl_db = _measure_cpml_reflection_db("TEz", npml=16)
    assert refl_db < -60.0, f"TEz CPML reflection too high: {refl_db:.2f} dB (expected < -60 dB)"


def test_pec_cavity_eigenfrequency_tmz():
    """Verify TM11 eigenfrequency of a dielectric-filled 2D PEC cavity within < 0.5%."""
    dx = 0.05
    nx, ny = 61, 49  # Lx = 3.0, Ly = 2.4
    eps_r = 2.25  # n = 1.5
    grid = YeeGrid2D(nx=nx, ny=ny, dx=dx, courant=0.95, npml_x=0, npml_y=0)

    f11_exact = (1.0 / (2.0 * math.sqrt(eps_r))) * math.sqrt(
        (1.0 / grid.lx) ** 2 + (1.0 / grid.ly) ** 2
    )
    pulse = GaussianPulse(f0=f11_exact * 1.2, fwidth=f11_exact * 0.9)
    n_steps = 3000

    res = FDTD2D(grid, eps_r=eps_r, polarization="TMz").run(
        n_steps=n_steps,
        sources=[PointSource2D(21, 17, pulse)],
        probes=[PointProbe2D("cav", 37, 29)],
    )

    sig = res.probes["cav"]
    # Zero-padded Hann-windowed FFT for sharp frequency peak localization
    win = np.hanning(len(sig))
    n_fft = 65536
    spec = np.abs(np.fft.rfft(sig * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=grid.dt)

    # Search around fundamental TM11 mode
    band = (freqs > 0.7 * f11_exact) & (freqs < 1.2 * f11_exact)
    f11_sim = float(freqs[band][np.argmax(spec[band])])
    rel_err = abs(f11_sim - f11_exact) / f11_exact
    assert rel_err < 0.005, (
        f"TM11 eigenfrequency error {rel_err*100:.3f}% >= 0.5% "
        f"(sim={f11_sim:.6f}, exact={f11_exact:.6f})"
    )


def test_pec_cavity_eigenfrequency_tez():
    """Verify TE10 & TE01 eigenfrequencies of a dielectric-filled 2D PEC cavity within < 0.5%."""
    dx = 0.05
    nx, ny = 61, 49  # Lx = 3.0, Ly = 2.4
    eps_r = 2.25
    grid = YeeGrid2D(nx=nx, ny=ny, dx=dx, courant=0.95, npml_x=0, npml_y=0)

    f10_exact = 1.0 / (2.0 * math.sqrt(eps_r) * grid.lx)
    f01_exact = 1.0 / (2.0 * math.sqrt(eps_r) * grid.ly)
    pulse = GaussianPulse(f0=0.5 * (f10_exact + f01_exact), fwidth=f01_exact * 0.9)
    n_steps = 9000

    res = FDTD2D(grid, eps_r=eps_r, polarization="TEz").run(
        n_steps=n_steps,
        sources=[PointSource2D(18, 15, pulse)],
        probes=[PointProbe2D("cav", 41, 31)],
    )

    # Skip initial excitation transient to avoid spectral leakage from the source pulse
    skip = int(2.0 * pulse.peak_time / grid.dt)
    sig = res.probes["cav"][skip:]
    win = np.hanning(len(sig))
    n_fft = 131072
    spec = np.abs(np.fft.rfft(sig * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=grid.dt)

    for label, f_exact in [("TE10", f10_exact), ("TE01", f01_exact)]:
        band = (freqs > 0.85 * f_exact) & (freqs < 1.15 * f_exact)
        f_sim = float(freqs[band][np.argmax(spec[band])])
        rel_err = abs(f_sim - f_exact) / f_exact
        assert rel_err < 0.005, (
            f"{label} eigenfrequency error {rel_err*100:.3f}% >= 0.5% "
            f"(sim={f_sim:.6f}, exact={f_exact:.6f})"
        )


def test_energy_conservation_pec_lossless():
    """Verify exact discrete Yee symplectic energy E^n*E^n + H^{n-1/2}*H^{n+1/2} conservation."""
    grid = YeeGrid2D(nx=41, ny=41, dx=0.05, courant=0.95, npml_x=0, npml_y=0)
    eps_r = np.full((grid.nx, grid.ny), 2.0, dtype=np.float64)
    pulse = GaussianPulse(f0=0.8, fwidth=0.6)
    sim = FDTD2D(grid, eps_r=eps_r, polarization="TMz")

    def yee_energy_at(step: int) -> float:
        r_prev = sim.run(n_steps=step - 1, sources=[PointSource2D(20, 20, pulse)])
        r_curr = sim.run(n_steps=step, sources=[PointSource2D(20, 20, pulse)])
        # At end of step-1 we have (E^n, H^{n-1/2}); at end of step we have (E^{n+1}, H^{n+1/2})
        ez = r_prev.final_fields["Ez"].astype(np.float64)
        hx_prev = r_prev.final_fields["Hx"].astype(np.float64)
        hy_prev = r_prev.final_fields["Hy"].astype(np.float64)
        hx_curr = r_curr.final_fields["Hx"].astype(np.float64)
        hy_curr = r_curr.final_fields["Hy"].astype(np.float64)
        return 0.5 * float(
            np.sum(eps_r * ez * ez) + np.sum(hx_prev * hx_curr) + np.sum(hy_prev * hy_curr)
        )

    # Pulse completely ends before step 400; compare exact Yee invariant at step 500 vs 1200
    e1 = yee_energy_at(500)
    e2 = yee_energy_at(1200)
    assert e1 > 1e-6
    rel_drift = abs(e2 - e1) / e1
    assert rel_drift < 1e-4, f"Discrete Yee energy drift too large: {rel_drift:.2e}"


def test_compiled_matches_eager_and_dft_monitor():
    """Verify compiled MLX kernel matches eager mode and on-the-fly DFT matches offline DFT."""
    grid = YeeGrid2D(nx=45, ny=45, dx=0.05, npml_x=10, npml_y=10)
    pulse = GaussianPulse(f0=1.0, fwidth=0.5)
    freqs = np.array([0.8, 1.0, 1.2])
    n_steps = 120

    res_comp = FDTD2D(grid, polarization="TMz", compiled=True).run(
        n_steps=n_steps,
        sources=[PointSource2D(22, 22, pulse)],
        probes=[PointProbe2D("p", 30, 22)],
        dft_monitors=[LineDFTMonitor2D("line", 30, slice(20, 25), freqs)],
    )
    res_eager = FDTD2D(grid, polarization="TMz", compiled=False).run(
        n_steps=n_steps,
        sources=[PointSource2D(22, 22, pulse)],
        probes=[PointProbe2D("p", 30, 22)],
        dft_monitors=[LineDFTMonitor2D("line", 30, slice(20, 25), freqs)],
    )

    np.testing.assert_allclose(res_comp.probes["p"], res_eager.probes["p"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(res_comp.final_fields["Ez"], res_eager.final_fields["Ez"], rtol=1e-5, atol=1e-6)

    # Compare on-the-fly DFT at point (30, 22) (index 2 in slice(20, 25)) with manual NumPy DFT
    t = np.arange(n_steps, dtype=np.float64) * grid.dt
    manual_dft = np.array(
        [np.sum(res_comp.probes["p"] * np.exp(-2j * np.pi * f * t)) * grid.dt for f in freqs]
    )
    np.testing.assert_allclose(res_comp.dft["line"][:, 2], manual_dft, rtol=1e-4, atol=1e-5)


def test_fdtd2d_contracts_cfl_pec_sources_and_unique_names():
    """Verify peer-review contract fixes: material CFL, physical current sources, TE order, PEC, unique names."""
    import pytest
    from maxwell_mlx.core import LineSource2D

    class _Impulse:
        def sample(self, t: np.ndarray) -> np.ndarray:
            return (np.arange(len(t)) == 0).astype(np.float64)

    grid = YeeGrid2D(nx=33, ny=33, dx=0.05, courant=0.95, npml_x=0, npml_y=0)
    src = PointSource2D(16, 16, _Impulse())
    line = LineSource2D(16, slice(15, 18), _Impulse())

    # 1. Material-aware CFL stability guard (eps_r=0.25 violates courant=0.95)
    for pol in ("TMz", "TEz"):
        with pytest.raises(ValueError, match="CFL"):
            FDTD2D(grid, eps_r=0.25, polarization=pol)

    # 2. Physical current source scaling & TEz H-before-E update order
    dt = grid.dt
    exp_tmz = -dt / (4.0 + 0.5 * 10.0 * dt)
    exp_tez = -dt / 2.0
    for s in (src, line):
        f_tm = FDTD2D(grid, eps_r=4.0, mu_r=2.0, sigma_e=10.0, polarization="TMz").run(1, [s]).final_fields
        assert np.isclose(f_tm["Ez"][16, 16], exp_tmz, rtol=1e-6)

        f_te = FDTD2D(grid, eps_r=4.0, mu_r=2.0, sigma_e=10.0, polarization="TEz").run(1, [s]).final_fields
        assert np.isclose(f_te["Hz"][16, 16], exp_tez, rtol=1e-6)
        assert float(np.max(np.abs(f_te["Ex"]))) > 0.0

    # Legacy additive mode remains explicitly selectable
    f_add = FDTD2D(grid, eps_r=4.0, polarization="TMz", source_mode="additive").run(1, [src]).final_fields
    assert np.isclose(f_add["Ez"][16, 16], dt, rtol=1e-6)

    # 3. Reject TMz source on outer PEC boundary
    with pytest.raises(ValueError, match="PEC"):
        FDTD2D(grid, polarization="TMz").run(1, [PointSource2D(0, 16, _Impulse())])

    # 4. Reject duplicate probe & DFT monitor names
    with pytest.raises(ValueError, match="Duplicate probe"):
        FDTD2D(grid).run(2, [src], probes=[PointProbe2D("p", 16, 16), PointProbe2D("p", 20, 16)])
    with pytest.raises(ValueError, match="Duplicate DFT"):
        FDTD2D(grid).run(
            2,
            [src],
            dft_monitors=[
                LineDFTMonitor2D("m", 16, slice(15, 18), np.array([1.0])),
                LineDFTMonitor2D("m", 20, slice(15, 18), np.array([1.0])),
            ],
        )
