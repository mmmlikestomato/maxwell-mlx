"""Apple MLX 2D FDTD solver (TMz and TEz polarizations) with CPML and mx.compile fusion."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import mlx.core as mx
import numpy as np

from maxwell_mlx.core.cpml import CPMLCoeffs2D, CPMLParams, build_cpml_2d
from maxwell_mlx.core.grid import YeeGrid2D
from maxwell_mlx.core.monitors import LineDFTMonitor2D, PointProbe2D
from maxwell_mlx.core.sources import LineSource2D, PointSource2D, UnidirectionalModeSource2D

Polarization = Literal["TMz", "TEz"]
Source2D = PointSource2D | LineSource2D | UnidirectionalModeSource2D


@dataclass
class FDTDResult2D:
    """Outputs and performance telemetry returned by ``FDTD2D.run``."""

    polarization: Polarization
    n_steps: int
    dt: float
    wall_time_s: float
    throughput_mcells_s: float
    final_fields: dict[str, np.ndarray]
    probes: dict[str, np.ndarray] = field(default_factory=dict)
    dft: dict[str, np.ndarray] = field(default_factory=dict)
    snapshots: list[np.ndarray] = field(default_factory=list)
    snapshot_steps: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pure functional Yee + CPML step kernels (mx.compile & mx.grad compatible)
# ---------------------------------------------------------------------------


def _step_tmz_pec(
    ez: mx.array,
    hx: mx.array,
    hy: mx.array,
    ca_ez: mx.array,
    cb_ez: mx.array,
    ch_x: mx.array,
    ch_y: mx.array,
    inv_dx: float,
    inv_dy: float,
) -> tuple[mx.array, mx.array, mx.array]:
    """One 2D TMz Yee step with outer PEC boundary (no PML overhead)."""
    hx = hx - ch_y * ((ez[:, 1:] - ez[:, :-1]) * inv_dy)
    hy = hy + ch_x * ((ez[1:, :] - ez[:-1, :]) * inv_dx)

    curl_h = (hy[1:, 1:-1] - hy[:-1, 1:-1]) * inv_dx - (hx[1:-1, 1:] - hx[1:-1, :-1]) * inv_dy
    ez_int = ca_ez * ez[1:-1, 1:-1] + cb_ez * curl_h
    ez = mx.pad(ez_int, ((1, 1), (1, 1)))
    return ez, hx, hy


def _step_tmz_cpml(
    ez: mx.array,
    hx: mx.array,
    hy: mx.array,
    psi_hx_y: mx.array,
    psi_hy_x: mx.array,
    psi_ez_x: mx.array,
    psi_ez_y: mx.array,
    ca_ez: mx.array,
    cb_ez: mx.array,
    ch_x: mx.array,
    ch_y: mx.array,
    b_ex: mx.array,
    a_ex: mx.array,
    inv_k_ex: mx.array,
    b_ey: mx.array,
    a_ey: mx.array,
    inv_k_ey: mx.array,
    b_hx: mx.array,
    a_hx: mx.array,
    inv_k_hx: mx.array,
    b_hy: mx.array,
    a_hy: mx.array,
    inv_k_hy: mx.array,
    inv_dx: float,
    inv_dy: float,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """One 2D TMz Yee step with stretched-coordinate CPML."""
    dez_dy = (ez[:, 1:] - ez[:, :-1]) * inv_dy
    psi_hx_y = b_hy * psi_hx_y + a_hy * dez_dy
    hx = hx - ch_y * (dez_dy * inv_k_hy + psi_hx_y)

    dez_dx = (ez[1:, :] - ez[:-1, :]) * inv_dx
    psi_hy_x = b_hx * psi_hy_x + a_hx * dez_dx
    hy = hy + ch_x * (dez_dx * inv_k_hx + psi_hy_x)

    dhy_dx = (hy[1:, 1:-1] - hy[:-1, 1:-1]) * inv_dx
    psi_ez_x = b_ex * psi_ez_x + a_ex * dhy_dx

    dhx_dy = (hx[1:-1, 1:] - hx[1:-1, :-1]) * inv_dy
    psi_ez_y = b_ey * psi_ez_y + a_ey * dhx_dy

    curl_h = (dhy_dx * inv_k_ex + psi_ez_x) - (dhx_dy * inv_k_ey + psi_ez_y)
    ez_int = ca_ez * ez[1:-1, 1:-1] + cb_ez * curl_h
    ez = mx.pad(ez_int, ((1, 1), (1, 1)))
    return ez, hx, hy, psi_hx_y, psi_hy_x, psi_ez_x, psi_ez_y


def _step_tez_pec(
    hz: mx.array,
    ex: mx.array,
    ey: mx.array,
    ca_ex: mx.array,
    cb_ex: mx.array,
    ca_ey: mx.array,
    cb_ey: mx.array,
    ch_z: mx.array,
    inv_dx: float,
    inv_dy: float,
) -> tuple[mx.array, mx.array, mx.array]:
    """One 2D TEz Yee step with outer PEC boundary (no PML overhead)."""
    curl_e = (ex[:, 1:] - ex[:, :-1]) * inv_dy - (ey[1:, :] - ey[:-1, :]) * inv_dx
    hz = hz + ch_z * curl_e

    ex_int = ca_ex * ex[:, 1:-1] + cb_ex * ((hz[:, 1:] - hz[:, :-1]) * inv_dy)
    ey_int = ca_ey * ey[1:-1, :] - cb_ey * ((hz[1:, :] - hz[:-1, :]) * inv_dx)

    ex = mx.pad(ex_int, ((0, 0), (1, 1)))
    ey = mx.pad(ey_int, ((1, 1), (0, 0)))
    return hz, ex, ey


def _step_tez_cpml(
    hz: mx.array,
    ex: mx.array,
    ey: mx.array,
    psi_hz_x: mx.array,
    psi_hz_y: mx.array,
    psi_ex_y: mx.array,
    psi_ey_x: mx.array,
    ca_ex: mx.array,
    cb_ex: mx.array,
    ca_ey: mx.array,
    cb_ey: mx.array,
    ch_z: mx.array,
    b_ex: mx.array,
    a_ex: mx.array,
    inv_k_ex: mx.array,
    b_ey: mx.array,
    a_ey: mx.array,
    inv_k_ey: mx.array,
    b_hx: mx.array,
    a_hx: mx.array,
    inv_k_hx: mx.array,
    b_hy: mx.array,
    a_hy: mx.array,
    inv_k_hy: mx.array,
    inv_dx: float,
    inv_dy: float,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """One 2D TEz Yee step with stretched-coordinate CPML."""
    dex_dy = (ex[:, 1:] - ex[:, :-1]) * inv_dy
    psi_hz_y = b_hy * psi_hz_y + a_hy * dex_dy

    dey_dx = (ey[1:, :] - ey[:-1, :]) * inv_dx
    psi_hz_x = b_hx * psi_hz_x + a_hx * dey_dx

    curl_e = (dex_dy * inv_k_hy + psi_hz_y) - (dey_dx * inv_k_hx + psi_hz_x)
    hz = hz + ch_z * curl_e

    dhz_dy = (hz[:, 1:] - hz[:, :-1]) * inv_dy
    psi_ex_y = b_ey * psi_ex_y + a_ey * dhz_dy
    ex_int = ca_ex * ex[:, 1:-1] + cb_ex * (dhz_dy * inv_k_ey + psi_ex_y)

    dhz_dx = (hz[1:, :] - hz[:-1, :]) * inv_dx
    psi_ey_x = b_ex * psi_ey_x + a_ex * dhz_dx
    ey_int = ca_ey * ey[1:-1, :] - cb_ey * (dhz_dx * inv_k_ex + psi_ey_x)

    ex = mx.pad(ex_int, ((0, 0), (1, 1)))
    ey = mx.pad(ey_int, ((1, 1), (0, 0)))
    return hz, ex, ey, psi_hz_x, psi_hz_y, psi_ex_y, psi_ey_x


# Compiled versions for Metal GPU kernel fusion
_step_tmz_pec_compiled = mx.compile(_step_tmz_pec)
_step_tmz_cpml_compiled = mx.compile(_step_tmz_cpml)
_step_tez_pec_compiled = mx.compile(_step_tez_pec)
_step_tez_cpml_compiled = mx.compile(_step_tez_cpml)


def _as_grid_array(val: float | np.ndarray | mx.array | None, shape: tuple[int, int], default: float) -> np.ndarray:
    if val is None:
        return np.full(shape, default, dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(shape, float(arr), dtype=np.float64)
    if arr.shape != shape:
        raise ValueError(f"Expected material shape {shape}, got {arr.shape}.")
    return arr


def _loss_coeffs(eps: np.ndarray, sigma: np.ndarray, dt: float) -> tuple[mx.array, mx.array]:
    """Semi-implicit Crank-Nicolson electric loss update coefficients."""
    half = 0.5 * sigma * dt / eps
    denom = 1.0 + half
    ca = (1.0 - half) / denom
    cb = (dt / eps) / denom
    return mx.array(ca, dtype=mx.float32), mx.array(cb, dtype=mx.float32)


class FDTD2D:
    """2D electromagnetic FDTD simulator powered by Apple MLX.

    Parameters
    ----------
    grid : YeeGrid2D
        Spatial grid, CFL step size, and CPML thicknesses.
    eps_r : float or ndarray of shape (nx, ny), optional
        Relative permittivity distribution (default 1.0).
    sigma_e : float or ndarray of shape (nx, ny), optional
        Electric conductivity in normalized units (default 0.0).
    mu_r : float or ndarray of shape (nx, ny), optional
        Relative permeability (default 1.0).
    polarization : {"TMz", "TEz"}
        ``TMz`` evolves (Ez, Hx, Hy); ``TEz`` evolves (Hz, Ex, Ey).
    cpml_params : CPMLParams, optional
        Polynomial CPML grading parameters.
    compiled : bool
        Use ``mx.compile`` kernel fusion on the time-stepping loop (default True).
    eval_every : int
        Evaluate MLX lazy graph every ``eval_every`` steps to keep Metal GPU saturated
        without growing unbounded graph depth (default 32).
    """

    def __init__(
        self,
        grid: YeeGrid2D,
        eps_r: float | np.ndarray | mx.array = 1.0,
        sigma_e: float | np.ndarray | mx.array = 0.0,
        mu_r: float | np.ndarray | mx.array = 1.0,
        polarization: Polarization = "TMz",
        cpml_params: CPMLParams | None = None,
        compiled: bool = True,
        eval_every: int = 32,
    ) -> None:
        if polarization not in ("TMz", "TEz"):
            raise ValueError(f"Unsupported polarization '{polarization}'. Choose 'TMz' or 'TEz'.")
        self.grid = grid
        self.polarization: Polarization = polarization
        self.compiled = compiled
        self.eval_every = max(1, int(eval_every))

        shape = (grid.nx, grid.ny)
        self.eps_r = _as_grid_array(eps_r, shape, 1.0)
        self.sigma_e = _as_grid_array(sigma_e, shape, 0.0)
        self.mu_r = _as_grid_array(mu_r, shape, 1.0)

        if np.any(self.eps_r <= 0.0) or np.any(self.mu_r <= 0.0):
            raise ValueError("eps_r and mu_r must be strictly positive everywhere.")
        if np.any(self.sigma_e < 0.0):
            raise ValueError("sigma_e must be non-negative everywhere.")

        dt = grid.dt
        if polarization == "TMz":
            self._ca_ez, self._cb_ez = _loss_coeffs(
                self.eps_r[1:-1, 1:-1], self.sigma_e[1:-1, 1:-1], dt
            )
            mu_hx = 0.5 * (self.mu_r[:, :-1] + self.mu_r[:, 1:])
            mu_hy = 0.5 * (self.mu_r[:-1, :] + self.mu_r[1:, :])
            self._ch_y = mx.array(dt / mu_hx, dtype=mx.float32)
            self._ch_x = mx.array(dt / mu_hy, dtype=mx.float32)
        else:
            eps_ex = 0.5 * (self.eps_r[:-1, 1:-1] + self.eps_r[1:, 1:-1])
            sig_ex = 0.5 * (self.sigma_e[:-1, 1:-1] + self.sigma_e[1:, 1:-1])
            self._ca_ex, self._cb_ex = _loss_coeffs(eps_ex, sig_ex, dt)

            eps_ey = 0.5 * (self.eps_r[1:-1, :-1] + self.eps_r[1:-1, 1:])
            sig_ey = 0.5 * (self.sigma_e[1:-1, :-1] + self.sigma_e[1:-1, 1:])
            self._ca_ey, self._cb_ey = _loss_coeffs(eps_ey, sig_ey, dt)

            mu_hz = 0.25 * (
                self.mu_r[:-1, :-1] + self.mu_r[1:, :-1] + self.mu_r[:-1, 1:] + self.mu_r[1:, 1:]
            )
            self._ch_z = mx.array(dt / mu_hz, dtype=mx.float32)

        self.cpml: CPMLCoeffs2D | None = build_cpml_2d(grid, cpml_params) if grid.has_pml else None

    def _prepare_sources(
        self, sources: list[Source2D], n_steps: int, primary_shape: tuple[int, int]
    ) -> tuple[
        list[tuple[tuple[slice | int, slice | int], mx.array, mx.array]],
        list[tuple[tuple[int, slice], mx.array, mx.array]],
    ]:
        """Pre-sample source waveforms and spatial profiles on the MLX device.

        Returns ``(post_primary_injections, pre_hy_injections)``.
        """
        dt = self.grid.dt
        dx = self.grid.dx
        times_e = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt
        times_h = np.arange(n_steps, dtype=np.float64) * dt
        post_e = []
        pre_hy = []
        for src in sources:
            if isinstance(src, PointSource2D):
                wave = mx.array(src.waveform.sample(times_e), dtype=mx.float32)
                post_e.append(((src.ix, src.iy), wave, mx.array(dt, dtype=mx.float32)))
            elif isinstance(src, LineSource2D):
                wave = mx.array(src.waveform.sample(times_e), dtype=mx.float32)
                idx = (src.x_slice, src.y_slice)
                dummy = np.empty(primary_shape, dtype=np.float32)[idx]
                if src.profile is None:
                    prof = np.ones_like(dummy, dtype=np.float32)
                else:
                    prof = np.asarray(src.profile, dtype=np.float32).reshape(dummy.shape)
                post_e.append((idx, wave, mx.array(prof * dt, dtype=mx.float32)))
            elif isinstance(src, UnidirectionalModeSource2D):
                if self.polarization != "TMz":
                    raise ValueError("UnidirectionalModeSource2D currently supports TMz only.")
                prof = np.asarray(src.profile, dtype=np.float64)
                eps_line = self.eps_r[src.ix, src.y_slice]
                sgn = float(src.direction)
                # Exact 1D Huygens/TFSF interface at x = ix - 0.5*sgn
                hy_idx = src.ix - 1 if sgn > 0 else src.ix
                wave_h = mx.array(src.waveform.sample(times_h), dtype=mx.float32)
                wave_e = mx.array(
                    src.waveform.sample(times_e + 0.5 * src.n_eff * dx), dtype=mx.float32
                )
                pre_hy.append(
                    ((hy_idx, src.y_slice), wave_h, mx.array((-sgn * dt / dx) * prof, dtype=mx.float32))
                )
                post_e.append(
                    (
                        (src.ix, src.y_slice),
                        wave_e,
                        mx.array((dt * src.n_eff / (eps_line * dx)) * prof, dtype=mx.float32),
                    )
                )
            else:
                raise TypeError(f"Unsupported source type: {type(src)}")
        return post_e, pre_hy

    def run(
        self,
        n_steps: int,
        sources: list[Source2D] | None = None,
        probes: list[PointProbe2D] | None = None,
        dft_monitors: list[LineDFTMonitor2D] | None = None,
        snapshot_every: int | None = None,
    ) -> FDTDResult2D:
        """Advance the 2D electromagnetic fields for ``n_steps`` time steps."""
        if n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}.")

        g = self.grid
        assert g.dy is not None
        inv_dx = float(1.0 / g.dx)
        inv_dy = float(1.0 / g.dy)
        src_list = sources or []
        probe_list = probes or []
        dft_list = dft_monitors or []

        if self.polarization == "TMz":
            primary_shape = (g.nx, g.ny)
            ez = mx.zeros((g.nx, g.ny), dtype=mx.float32)
            hx = mx.zeros((g.nx, g.ny - 1), dtype=mx.float32)
            hy = mx.zeros((g.nx - 1, g.ny), dtype=mx.float32)
            if self.cpml is not None:
                psi_hx_y = mx.zeros((g.nx, g.ny - 1), dtype=mx.float32)
                psi_hy_x = mx.zeros((g.nx - 1, g.ny), dtype=mx.float32)
                psi_ez_x = mx.zeros((g.nx - 2, g.ny - 2), dtype=mx.float32)
                psi_ez_y = mx.zeros((g.nx - 2, g.ny - 2), dtype=mx.float32)
            step_pec = _step_tmz_pec_compiled if self.compiled else _step_tmz_pec
            step_cpml = _step_tmz_cpml_compiled if self.compiled else _step_tmz_cpml
        else:
            primary_shape = (g.nx - 1, g.ny - 1)
            hz = mx.zeros((g.nx - 1, g.ny - 1), dtype=mx.float32)
            ex = mx.zeros((g.nx - 1, g.ny), dtype=mx.float32)
            ey = mx.zeros((g.nx, g.ny - 1), dtype=mx.float32)
            if self.cpml is not None:
                psi_hz_x = mx.zeros((g.nx - 1, g.ny - 1), dtype=mx.float32)
                psi_hz_y = mx.zeros((g.nx - 1, g.ny - 1), dtype=mx.float32)
                psi_ex_y = mx.zeros((g.nx - 1, g.ny - 2), dtype=mx.float32)
                psi_ey_x = mx.zeros((g.nx - 2, g.ny - 1), dtype=mx.float32)
            step_pec = _step_tez_pec_compiled if self.compiled else _step_tez_pec
            step_cpml = _step_tez_cpml_compiled if self.compiled else _step_tez_cpml

        prep_sources, pre_hy_sources = self._prepare_sources(src_list, n_steps, primary_shape)

        # Probe buffers on device (list of MLX scalars stacked at end)
        probe_traces: dict[str, list[mx.array]] = {p.name: [] for p in probe_list}

        # On-the-fly DFT accumulators (real, imag) per monitor
        dft_state: list[tuple[LineDFTMonitor2D, mx.array, mx.array, mx.array, mx.array]] = []
        for mon in dft_list:
            cos_t, sin_t = mon.phase_factors(n_steps, g.dt)
            dummy_line = np.empty(primary_shape, dtype=np.float32)[mon.x_slice, mon.y_slice]
            n_freqs = mon.frequencies.size
            acc_re = mx.zeros((n_freqs,) + dummy_line.shape, dtype=mx.float32)
            acc_im = mx.zeros((n_freqs,) + dummy_line.shape, dtype=mx.float32)
            dft_state.append((mon, mx.array(cos_t), mx.array(sin_t), acc_re, acc_im))

        snapshots: list[np.ndarray] = []
        snapshot_steps: list[int] = []

        # Materialize initial arrays before timing
        if self.polarization == "TMz":
            mx.eval(ez, hx, hy)
        else:
            mx.eval(hz, ex, ey)

        t_start = time.perf_counter()

        for step in range(n_steps):
            if self.polarization == "TMz":
                for idx_h, wave_h, scale_h in pre_hy_sources:
                    hy = hy.at[idx_h].add(wave_h[step] * scale_h)
                if self.cpml is None:
                    ez, hx, hy = step_pec(
                        ez, hx, hy, self._ca_ez, self._cb_ez, self._ch_x, self._ch_y, inv_dx, inv_dy
                    )
                else:
                    c = self.cpml
                    ez, hx, hy, psi_hx_y, psi_hy_x, psi_ez_x, psi_ez_y = step_cpml(
                        ez,
                        hx,
                        hy,
                        psi_hx_y,
                        psi_hy_x,
                        psi_ez_x,
                        psi_ez_y,
                        self._ca_ez,
                        self._cb_ez,
                        self._ch_x,
                        self._ch_y,
                        c.b_ex,
                        c.a_ex,
                        c.inv_k_ex,
                        c.b_ey,
                        c.a_ey,
                        c.inv_k_ey,
                        c.b_hx,
                        c.a_hx,
                        c.inv_k_hx,
                        c.b_hy,
                        c.a_hy,
                        c.inv_k_hy,
                        inv_dx,
                        inv_dy,
                    )
                for idx, wave, scale in prep_sources:
                    ez = ez.at[idx].add(wave[step] * scale)
                primary = ez
            else:
                if self.cpml is None:
                    hz, ex, ey = step_pec(
                        hz,
                        ex,
                        ey,
                        self._ca_ex,
                        self._cb_ex,
                        self._ca_ey,
                        self._cb_ey,
                        self._ch_z,
                        inv_dx,
                        inv_dy,
                    )
                else:
                    c = self.cpml
                    hz, ex, ey, psi_hz_x, psi_hz_y, psi_ex_y, psi_ey_x = step_cpml(
                        hz,
                        ex,
                        ey,
                        psi_hz_x,
                        psi_hz_y,
                        psi_ex_y,
                        psi_ey_x,
                        self._ca_ex,
                        self._cb_ex,
                        self._ca_ey,
                        self._cb_ey,
                        self._ch_z,
                        c.b_ex,
                        c.a_ex,
                        c.inv_k_ex,
                        c.b_ey,
                        c.a_ey,
                        c.inv_k_ey,
                        c.b_hx,
                        c.a_hx,
                        c.inv_k_hx,
                        c.b_hy,
                        c.a_hy,
                        c.inv_k_hy,
                        inv_dx,
                        inv_dy,
                    )
                for idx, wave, scale in prep_sources:
                    hz = hz.at[idx].add(wave[step] * scale)
                primary = hz

            for p in probe_list:
                probe_traces[p.name].append(primary[p.ix, p.iy])

            for i_mon, (mon, cos_t, sin_t, acc_re, acc_im) in enumerate(dft_state):
                line_val = primary[mon.x_slice, mon.y_slice]
                c_w = cos_t[step]
                s_w = sin_t[step]
                # Broadcast (n_freqs, 1...) * (1, *line_shape)
                expand = (slice(None),) + (None,) * line_val.ndim
                acc_re = acc_re + c_w[expand] * line_val[None, ...]
                acc_im = acc_im + s_w[expand] * line_val[None, ...]
                dft_state[i_mon] = (mon, cos_t, sin_t, acc_re, acc_im)

            if snapshot_every is not None and snapshot_every > 0 and (step % snapshot_every == 0):
                mx.eval(primary)
                snapshots.append(np.array(primary, copy=True))
                snapshot_steps.append(step)

            if (step + 1) % self.eval_every == 0:
                to_eval = [primary]
                if self.polarization == "TMz":
                    to_eval.extend([hx, hy])
                    if self.cpml is not None:
                        to_eval.extend([psi_hx_y, psi_hy_x, psi_ez_x, psi_ez_y])
                else:
                    to_eval.extend([ex, ey])
                    if self.cpml is not None:
                        to_eval.extend([psi_hz_x, psi_hz_y, psi_ex_y, psi_ey_x])
                for _, _, _, acc_re, acc_im in dft_state:
                    to_eval.extend([acc_re, acc_im])
                mx.eval(*to_eval)

        # Final synchronization before stopping wall timer
        if self.polarization == "TMz":
            final_eval = [ez, hx, hy]
        else:
            final_eval = [hz, ex, ey]
        for _, _, _, acc_re, acc_im in dft_state:
            final_eval.extend([acc_re, acc_im])
        probe_arrays: dict[str, mx.array] = {}
        for name, trace in probe_traces.items():
            stacked = mx.stack(trace)
            probe_arrays[name] = stacked
            final_eval.append(stacked)
        mx.eval(*final_eval)

        wall_time = time.perf_counter() - t_start
        throughput = (g.n_cells * n_steps) / (wall_time * 1e6)

        if self.polarization == "TMz":
            final_fields = {"Ez": np.array(ez), "Hx": np.array(hx), "Hy": np.array(hy)}
        else:
            final_fields = {"Hz": np.array(hz), "Ex": np.array(ex), "Ey": np.array(ey)}

        probes_out = {name: np.array(arr, dtype=np.float64) for name, arr in probe_arrays.items()}
        dft_out = {
            mon.name: np.array(acc_re, dtype=np.float64) + 1j * np.array(acc_im, dtype=np.float64)
            for mon, _, _, acc_re, acc_im in dft_state
        }

        return FDTDResult2D(
            polarization=self.polarization,
            n_steps=n_steps,
            dt=g.dt,
            wall_time_s=wall_time,
            throughput_mcells_s=throughput,
            final_fields=final_fields,
            probes=probes_out,
            dft=dft_out,
            snapshots=snapshots,
            snapshot_steps=snapshot_steps,
        )
