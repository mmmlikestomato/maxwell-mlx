"""Memory-wall-free Reverse-Reconstruction Adjoint for 2D TMz FDTD in Apple MLX.

Inspired by arXiv:2609.30039 ("Inverse design of large-scale freeform meta-optics by
breaking the memory wall of full-wave simulation", Oct 2026).

Key idea:
    - Conventional time-domain autodiff stores the entire 2D forward field at every
      step: memory scales as O(N_t * N_x * N_y), hitting the 16 GB unified memory wall
      on long runs or large grids.
    - Inside a lossless non-PML interior box enclosing the design region, the Yee leapfrog
      update is symplectic and exactly time-reversible given ONLY the 4 one-cell-thick
      magnetic perimeter strips at each step plus the final interior state.
    - Memory drops from O(N_t * W * H) to O(W * H + 2 * N_t * (W + H)).
    - The adjoint sweep uses the discrete transpose of the Yee+CPML step,
      via MLX VJP or two native Metal gather kernels.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from maxwell_mlx.core.cpml import CPMLCoeffs2D, CPMLParams, build_cpml_2d
from maxwell_mlx.core.grid import YeeGrid2D
from maxwell_mlx.core.sources import (
    LineSource2D,
    PointSource2D,
    UnidirectionalModeSource2D,
)
from maxwell_mlx.fdtd.solver2d import (
    SourceMode,
    _step_tmz_cpml,
    _step_tmz_cpml_compiled,
)

Source2D = PointSource2D | LineSource2D | UnidirectionalModeSource2D


@dataclass(frozen=True)
class ModeOverlapObjective:
    """Multi-frequency DFT linear projection objective on a 1D monitor slice.

    For each frequency f_k, computes complex mode overlap:
        c_k = sum_s conj(w_k[s]) * sum_{n=0}^{N-1} Ez^{n+1}[monitor](s) * exp(-j 2*pi f_k n dt) * dt
    and normalized transmission T_k = |c_k|^2 / norm_k.
    - If ``target_transmissions`` is None: maximizes J = sum_k f_weights[k] * T_k.
    - If ``target_transmissions`` is given: maximizes J = 1 - sum_k f_weights[k] * (T_k - T_target[k])^2.
    """

    x_slice: slice | int
    y_slice: slice | int
    frequencies: np.ndarray
    mode_weights: np.ndarray  # shape (n_freqs, *line_shape) or (*line_shape,), complex or real
    freq_weights: np.ndarray | None = None
    norm_powers: np.ndarray | None = None  # Reference incident power |c_ref(f_k)|^2
    target_transmissions: np.ndarray | None = None


@dataclass
class AdjointResult2D:
    """Outputs of a forward + reverse-reconstruction adjoint pass."""

    objective: float
    grad_eps_design: np.ndarray  # shape matching design_slice
    overlaps: np.ndarray  # complex shape (n_freqs,)
    transmissions: np.ndarray  # real shape (n_freqs,)
    forward_time_s: float
    adjoint_time_s: float
    boundary_bytes: int
    naive_volume_bytes: int
    final_ez: np.ndarray


def _reconstruct_interior_step(
    ez_next: mx.array,
    hx_half: mx.array,
    hy_half: mx.array,
    hy_left: mx.array,
    hy_right: mx.array,
    hx_bot: mx.array,
    hx_top: mx.array,
    cb_box: mx.array,
    dt: float,
    inv_dx: float,
    inv_dy: float,
) -> tuple[mx.array, mx.array, mx.array]:
    """Exactly invert one lossless Yee leapfrog step inside the interior box.

    Shapes inside box of interior Ez size (W, H):
        ez_next  : (W, H)          = E_z^{n+1} on [x0..x1, y0..y1]
        hx_half  : (W, H - 1)      = H_x^{n+1/2} strictly inside [x0..x1, y0..y1-1]
        hy_half  : (W - 1, H)      = H_y^{n+1/2} strictly inside [x0..x1-1, y0..y1]
        hy_left  : (1, H)          = H_y^{n+1/2} at x = x0 - 1
        hy_right : (1, H)          = H_y^{n+1/2} at x = x1
        hx_bot   : (W, 1)          = H_x^{n+1/2} at y = y0 - 1
        hx_top   : (W, 1)          = H_x^{n+1/2} at y = y1

    Returns:
        ez_prev     : (W, H)       = E_z^{n}
        hx_prev     : (W, H - 1)   = H_x^{n-1/2}
        hy_prev     : (W - 1, H)   = H_y^{n-1/2}
    """
    hy_full = mx.concatenate([hy_left, hy_half, hy_right], axis=0)  # (W + 1, H)
    hx_full = mx.concatenate([hx_bot, hx_half, hx_top], axis=1)  # (W, H + 1)

    curl_h = (hy_full[1:, :] - hy_full[:-1, :]) * inv_dx - (hx_full[:, 1:] - hx_full[:, :-1]) * inv_dy
    ez_prev = ez_next - cb_box * curl_h

    hx_prev = hx_half + dt * ((ez_prev[:, 1:] - ez_prev[:, :-1]) * inv_dy)
    hy_prev = hy_half - dt * ((ez_prev[1:, :] - ez_prev[:-1, :]) * inv_dx)
    return ez_prev, hx_prev, hy_prev


_reconstruct_interior_compiled = mx.compile(_reconstruct_interior_step)


def _make_compiled_adjoint_vjp(
    ca_ez: mx.array,
    cb_ez: mx.array,
    ch_x: mx.array,
    ch_y: mx.array,
    c: CPMLCoeffs2D,
    inv_dx: float,
    inv_dy: float,
    shapes: list[tuple[int, ...]],
):
    """Build a compiled Metal kernel for the exact linear transpose of one TMz+CPML step."""
    zeros = tuple(mx.zeros(s, dtype=mx.float32) for s in shapes)

    def _single_step(ez, hx, hy, psi_hx_y, psi_hy_x, psi_ez_x, psi_ez_y):
        return _step_tmz_cpml(
            ez,
            hx,
            hy,
            psi_hx_y,
            psi_hy_x,
            psi_ez_x,
            psi_ez_y,
            ca_ez,
            cb_ez,
            ch_x,
            ch_y,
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

    def _vjp_step(bar_ez, bar_hx, bar_hy, bar_psi_hx_y, bar_psi_hy_x, bar_psi_ez_x, bar_psi_ez_y):
        _, grads = mx.vjp(
            _single_step,
            list(zeros),
            [bar_ez, bar_hx, bar_hy, bar_psi_hx_y, bar_psi_hy_x, bar_psi_ez_x, bar_psi_ez_y],
        )
        return tuple(grads)

    return mx.compile(_vjp_step)


class ReverseAdjointFDTD2D:
    """Memory-wall-free differentiable 2D TMz FDTD engine on Apple MLX.

    Parameters
    ----------
    grid : YeeGrid2D
        Spatial grid (must have PML > 0; lossless dielectric design region lies inside
        the non-PML interior box).
    design_slice : tuple[slice, slice]
        ``(slice(dx0, dx1), slice(dy0, dy1))`` locating the optimizable permittivity
        region strictly inside the non-PML interior.
    sources : list[Source2D]
        Soft sources. ``PointSource2D`` and ``LineSource2D`` sources may lie outside or
        inside ``design_slice`` (internal injections are undone exactly during backward
        reconstruction). ``UnidirectionalModeSource2D`` must lie outside ``design_slice``
        (including its magnetic Huygens interface). All sources must lie strictly inside
        the outer PEC walls.
    objective : ModeOverlapObjective
        Multi-frequency complex mode-overlap objective on a 1D monitor slice.
    engine : {"standard", "metal", "auto"}
        Use MLX VJP, the GPU-only Metal transpose, or select by active device.
        Forward propagation and interior reconstruction are unchanged.
    cpml_params : CPMLParams, optional
        CPML grading parameters.
    checkpoint_every : int, optional
        Optional periodic full-box checkpoint interval (default 0 = pure boundary
        reconstruction with zero interior snapshots; set e.g. 500 for ultra-long runs
        to prevent float32 roundoff drift).
    eval_every : int
        Chunked MLX evaluation cadence (default 32).
    source_mode : {"current", "additive"}
        Soft-source injection convention for ``PointSource2D`` / ``LineSource2D``:
        ``"current"`` (default) injects physical ``-dt / eps_r * J_z``; ``"additive"``
        adds ``+dt * drive`` directly (legacy convention).
    """

    def __init__(
        self,
        grid: YeeGrid2D,
        design_slice: tuple[slice, slice],
        sources: list[Source2D],
        objective: ModeOverlapObjective,
        *,
        cpml_params: CPMLParams | None = None,
        checkpoint_every: int = 0,
        eval_every: int = 32,
        source_mode: SourceMode = "current",
        engine: str = "standard",
    ) -> None:
        if not grid.has_pml:
            raise ValueError("ReverseAdjointFDTD2D currently requires CPML (npml_x, npml_y > 0).")
        if source_mode not in ("current", "additive"):
            raise ValueError(f"Unsupported source_mode '{source_mode}'. Choose 'current' or 'additive'.")
        if engine not in ("standard", "metal", "auto"):
            raise ValueError("adjoint engine must be standard, metal or auto")
        self.engine = engine
        self.grid = grid
        self.design_slice = design_slice
        self.sources = sources
        self.objective = objective
        self.cpml = build_cpml_2d(grid, cpml_params)
        self.checkpoint_every = max(0, int(checkpoint_every))
        self.eval_every = max(1, int(eval_every))
        self.source_mode: SourceMode = source_mode

        # Tight reconstruction box = design_slice (must be strictly inside non-PML region!)
        sx, sy = design_slice
        x0, x1 = int(sx.start), int(sx.stop)
        y0, y1 = int(sy.start), int(sy.stop)
        if x0 < max(1, grid.npml_x) or x1 > grid.nx - 1 - grid.npml_x:
            raise ValueError(
                f"design_slice x=[{x0},{x1}) must lie strictly inside non-PML x=[{grid.npml_x},{grid.nx-1-grid.npml_x})."
            )
        if y0 < max(1, grid.npml_y) or y1 > grid.ny - 1 - grid.npml_y:
            raise ValueError(
                f"design_slice y=[{y0},{y1}) must lie strictly inside non-PML y=[{grid.npml_y},{grid.ny-1-grid.npml_y})."
            )
        self.box = (x0, x1, y0, y1)  # Ez interior box [x0:x1, y0:y1] of size (W, H)
        self._validate_sources()

    def _validate_sources(self) -> None:
        """Validate source bounds, PEC clearance, and UnidirectionalModeSource2D box clearance."""
        g = self.grid
        x0, x1, y0, y1 = self.box
        for src in self.sources:
            if isinstance(src, PointSource2D):
                idx: tuple[slice | int, slice | int] = (src.ix, src.iy)
            elif isinstance(src, LineSource2D):
                idx = (src.x_slice, src.y_slice)
            elif isinstance(src, UnidirectionalModeSource2D):
                idx = (src.ix, src.y_slice)
            else:
                raise TypeError(f"Unsupported source type: {type(src)}")

            mask = np.zeros((g.nx, g.ny), dtype=bool)
            try:
                mask[idx] = True
            except IndexError as exc:
                raise ValueError(f"Source index {idx} out of bounds for grid {(g.nx, g.ny)}.") from exc
            if mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any():
                raise ValueError(f"TMz source at {idx} intersects the outer PEC boundary.")

            if isinstance(src, UnidirectionalModeSource2D):
                if mask[x0:x1, y0:y1].any():
                    raise ValueError(
                        "UnidirectionalModeSource2D Ez plane cannot overlap design_slice "
                        f"[{x0}:{x1}, {y0}:{y1}]."
                    )
                hy_idx = src.ix - 1 if src.direction > 0 else src.ix
                hy_mask = np.zeros((g.nx - 1, g.ny), dtype=bool)
                hy_mask[hy_idx, src.y_slice] = True
                if hy_mask[x0 : max(x0, x1 - 1), y0:y1].any():
                    raise ValueError(
                        "UnidirectionalModeSource2D Hy interface cannot overlap the interior of "
                        f"design_slice [{x0}:{x1}, {y0}:{y1}]."
                    )

    def _prepare_sources(
        self, n_steps: int, eps_arr: np.ndarray
    ) -> tuple[
        list[tuple[tuple[slice | int, slice | int], mx.array, mx.array]],
        list[tuple[tuple[int, slice], mx.array, mx.array]],
        list[tuple[tuple[slice | int, slice | int], mx.array, mx.array]],
    ]:
        g = self.grid
        dt = g.dt
        dx = g.dx
        x0, x1, y0, y1 = self.box
        times_e = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt
        times_h = np.arange(n_steps, dtype=np.float64) * dt
        scale_field = (-dt / eps_arr) if self.source_mode == "current" else np.full((g.nx, g.ny), dt, dtype=np.float64)
        post_e = []
        pre_hy = []
        internal_box_sources = []
        for src in self.sources:
            if isinstance(src, PointSource2D):
                idx: tuple[slice | int, slice | int] = (src.ix, src.iy)
                wave = mx.array(src.waveform.sample(times_e), dtype=mx.float32)
                s_val = float(scale_field[idx])
                post_e.append((idx, wave, mx.array(s_val, dtype=mx.float32)))
                if x0 <= src.ix < x1 and y0 <= src.iy < y1:
                    internal_box_sources.append(
                        ((src.ix - x0, src.iy - y0), wave, mx.array(-s_val, dtype=mx.float32))
                    )
            elif isinstance(src, LineSource2D):
                idx = (src.x_slice, src.y_slice)
                wave = mx.array(src.waveform.sample(times_e), dtype=mx.float32)
                scale_sub = np.asarray(scale_field[idx], dtype=np.float64)
                prof = (
                    np.ones_like(scale_sub, dtype=np.float64)
                    if src.profile is None
                    else np.asarray(src.profile, dtype=np.float64).reshape(scale_sub.shape)
                )
                eff_scale = prof * scale_sub
                post_e.append((idx, wave, mx.array(eff_scale.astype(np.float32))))
                # Check if any part of this line source intersects the reconstruction box
                full_scale = np.zeros((g.nx, g.ny), dtype=np.float64)
                full_scale[idx] = eff_scale
                box_scale = full_scale[x0:x1, y0:y1]
                nz = np.nonzero(box_scale)
                if nz[0].size > 0:
                    rx0, rx1 = int(nz[0].min()), int(nz[0].max()) + 1
                    ry0, ry1 = int(nz[1].min()), int(nz[1].max()) + 1
                    sub = box_scale[rx0:rx1, ry0:ry1]
                    if rx1 - rx0 == 1 and ry1 - ry0 == 1:
                        internal_box_sources.append(
                            ((rx0, ry0), wave, mx.array(-float(sub[0, 0]), dtype=mx.float32))
                        )
                    else:
                        internal_box_sources.append(
                            ((slice(rx0, rx1), slice(ry0, ry1)), wave, mx.array((-sub).astype(np.float32)))
                        )
            elif isinstance(src, UnidirectionalModeSource2D):
                prof = np.asarray(src.profile, dtype=np.float64)
                eps_line = eps_arr[src.ix, src.y_slice]
                sgn = float(src.direction)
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
        return post_e, pre_hy, internal_box_sources

    def value_and_grad(self, eps_full: np.ndarray, n_steps: int) -> AdjointResult2D:
        """Compute objective value and exact gradient dJ/d(eps_r) on ``design_slice``."""
        native = self.engine == "metal" or (self.engine == "auto" and mx.default_device() == mx.gpu)
        if native and mx.default_device() != mx.gpu:
            raise ValueError("Metal adjoint requires GPU")
        g = self.grid
        assert g.dy is not None
        dt = float(g.dt)
        inv_dx = float(1.0 / g.dx)
        inv_dy = float(1.0 / g.dy)
        x0, x1, y0, y1 = self.box
        w_box, h_box = x1 - x0, y1 - y0

        eps_arr = np.asarray(eps_full, dtype=np.float64)
        if eps_arr.shape != (g.nx, g.ny):
            raise ValueError(f"Expected eps_full shape {(g.nx, g.ny)}, got {eps_arr.shape}.")
        if not np.all(np.isfinite(eps_arr)) or np.any(eps_arr <= 0.0):
            raise ValueError("eps_full must be finite and strictly positive everywhere.")
        if g.courant >= math.sqrt(float(eps_arr.min())):
            raise ValueError(
                f"Material CFL stability violated: grid.courant={g.courant:.4f} >= "
                f"sqrt(min(eps_r))={math.sqrt(float(eps_arr.min())):.4f}."
            )

        ca_ez = mx.ones((g.nx - 2, g.ny - 2), dtype=mx.float32)
        cb_ez = mx.array(dt / eps_arr[1:-1, 1:-1], dtype=mx.float32)
        cb_box = mx.array(dt / eps_arr[x0:x1, y0:y1], dtype=mx.float32)
        inv_eps_box = mx.array(1.0 / eps_arr[x0:x1, y0:y1], dtype=mx.float32)
        ch_x = mx.full((g.nx - 1, g.ny), dt, dtype=mx.float32)
        ch_y = mx.full((g.nx, g.ny - 1), dt, dtype=mx.float32)

        c = self.cpml
        prep_sources, pre_hy_sources, internal_box_sources = self._prepare_sources(n_steps, eps_arr)

        # Objective monitor setup
        obj = self.objective
        freqs = np.asarray(obj.frequencies, dtype=np.float64)
        n_freqs = freqs.size
        t_arr = np.arange(n_steps, dtype=np.float64)[:, None] * dt
        angles = 2.0 * math.pi * t_arr * freqs[None, :]
        cos_t = mx.array((np.cos(angles) * dt).astype(np.float32))
        sin_t = mx.array((-np.sin(angles) * dt).astype(np.float32))

        mon_dummy = np.empty((g.nx, g.ny), dtype=np.float32)[obj.x_slice, obj.y_slice]
        raw_w = np.asarray(obj.mode_weights, dtype=np.complex128)
        if raw_w.shape == mon_dummy.shape:
            w_conj = np.broadcast_to(np.conj(raw_w)[None, ...], (n_freqs,) + mon_dummy.shape).copy()
        elif raw_w.shape == (n_freqs,) + mon_dummy.shape:
            w_conj = np.conj(raw_w).copy()
        else:
            raise ValueError(f"mode_weights shape {raw_w.shape} incompatible with monitor {mon_dummy.shape}.")

        f_weights = (
            np.ones(n_freqs, dtype=np.float64) / n_freqs
            if obj.freq_weights is None
            else np.asarray(obj.freq_weights, dtype=np.float64)
        )
        norms = (
            np.ones(n_freqs, dtype=np.float64)
            if obj.norm_powers is None
            else np.asarray(obj.norm_powers, dtype=np.float64)
        )

        # ---------------------- FORWARD PASS ----------------------
        ez = mx.zeros((g.nx, g.ny), dtype=mx.float32)
        hx = mx.zeros((g.nx, g.ny - 1), dtype=mx.float32)
        hy = mx.zeros((g.nx - 1, g.ny), dtype=mx.float32)
        psi_hx_y = mx.zeros((g.nx, g.ny - 1), dtype=mx.float32)
        psi_hy_x = mx.zeros((g.nx - 1, g.ny), dtype=mx.float32)
        psi_ez_x = mx.zeros((g.nx - 2, g.ny - 2), dtype=mx.float32)
        psi_ez_y = mx.zeros((g.nx - 2, g.ny - 2), dtype=mx.float32)

        acc_re = mx.zeros((n_freqs,) + mon_dummy.shape, dtype=mx.float32)
        acc_im = mx.zeros((n_freqs,) + mon_dummy.shape, dtype=mx.float32)

        # Boundary perimeter strip chunks: every eval_every steps we stack into compact
        # contiguous buffers so MLX strided slice views immediately release the parent 2D H arrays!
        hy_left_buf: list[mx.array] = []
        hy_right_buf: list[mx.array] = []
        hx_bot_buf: list[mx.array] = []
        hx_top_buf: list[mx.array] = []
        hy_left_chunks: list[mx.array] = []
        hy_right_chunks: list[mx.array] = []
        hx_bot_chunks: list[mx.array] = []
        hx_top_chunks: list[mx.array] = []
        checkpoints: dict[int, tuple[mx.array, mx.array, mx.array]] = {}

        mx.eval(ez, hx, hy)
        t0_fwd = time.perf_counter()

        expand = (slice(None),) + (None,) * mon_dummy.ndim
        for step in range(n_steps):
            for idx_h, wave_h, scale_h in pre_hy_sources:
                hy = hy.at[idx_h].add(wave_h[step] * scale_h)
            ez, hx, hy, psi_hx_y, psi_hy_x, psi_ez_x, psi_ez_y = _step_tmz_cpml_compiled(
                ez,
                hx,
                hy,
                psi_hx_y,
                psi_hy_x,
                psi_ez_x,
                psi_ez_y,
                ca_ez,
                cb_ez,
                ch_x,
                ch_y,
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

            # Record ONLY the 4 one-cell-thick H strips bounding design_slice
            hy_left_buf.append(hy[x0 - 1 : x0, y0:y1])
            hy_right_buf.append(hy[x1 - 1 : x1, y0:y1])
            hx_bot_buf.append(hx[x0:x1, y0 - 1 : y0])
            hx_top_buf.append(hx[x0:x1, y1 - 1 : y1])

            if self.checkpoint_every > 0 and ((step + 1) % self.checkpoint_every == 0):
                checkpoints[step + 1] = (
                    ez[x0:x1, y0:y1] + 0.0,
                    hx[x0:x1, y0 : y1 - 1] + 0.0,
                    hy[x0 : x1 - 1, y0:y1] + 0.0,
                )

            mon_val = ez[obj.x_slice, obj.y_slice]
            acc_re = acc_re + cos_t[step][expand] * mon_val[None, ...]
            acc_im = acc_im + sin_t[step][expand] * mon_val[None, ...]

            if (step + 1) % self.eval_every == 0 or (step + 1) == n_steps:
                c_hl = mx.stack(hy_left_buf, axis=0)
                c_hr = mx.stack(hy_right_buf, axis=0)
                c_hb = mx.stack(hx_bot_buf, axis=0)
                c_ht = mx.stack(hx_top_buf, axis=0)
                hy_left_buf.clear()
                hy_right_buf.clear()
                hx_bot_buf.clear()
                hx_top_buf.clear()
                mx.eval(
                    ez,
                    hx,
                    hy,
                    psi_hx_y,
                    psi_hy_x,
                    psi_ez_x,
                    psi_ez_y,
                    acc_re,
                    acc_im,
                    c_hl,
                    c_hr,
                    c_hb,
                    c_ht,
                )
                hy_left_chunks.append(c_hl)
                hy_right_chunks.append(c_hr)
                hx_bot_chunks.append(c_hb)
                hx_top_chunks.append(c_ht)

        # Concatenate compact boundary strip chunks into contiguous device tensors
        hy_left_all = mx.concatenate(hy_left_chunks, axis=0)  # (N_t, 1, H)
        hy_right_all = mx.concatenate(hy_right_chunks, axis=0)  # (N_t, 1, H)
        hx_bot_all = mx.concatenate(hx_bot_chunks, axis=0)  # (N_t, W, 1)
        hx_top_all = mx.concatenate(hx_top_chunks, axis=0)  # (N_t, W, 1)
        hy_left_chunks.clear()
        hy_right_chunks.clear()
        hx_bot_chunks.clear()
        hx_top_chunks.clear()

        ez_box = ez[x0:x1, y0:y1]
        hx_box = hx[x0:x1, y0 : y1 - 1]
        hy_box = hy[x0 : x1 - 1, y0:y1]

        mx.eval(ez, ez_box, hx_box, hy_box, acc_re, acc_im, hy_left_all, hy_right_all, hx_bot_all, hx_top_all)
        fwd_time = time.perf_counter() - t0_fwd

        # Compute objective and monitor adjoint source weights:
        dft_c = np.array(acc_re, dtype=np.float64) + 1j * np.array(acc_im, dtype=np.float64)
        sum_axes = tuple(range(1, dft_c.ndim))
        overlaps = np.sum(w_conj * dft_c, axis=sum_axes)  # shape (n_freqs,)
        transmissions = (np.abs(overlaps) ** 2) / norms
        if obj.target_transmissions is None:
            objective_val = float(np.sum(f_weights * transmissions))
            dJ_dT = f_weights
        else:
            targets = np.asarray(obj.target_transmissions, dtype=np.float64)
            diff = transmissions - targets
            objective_val = float(1.0 - np.sum(f_weights * (diff**2)))
            dJ_dT = -2.0 * f_weights * diff

        # Exact derivative dJ / d(Ez^{n+1}[mon](s)) = Re( sum_k 2 * (dJ_dT_k/norm_k) * conj(c_k) * w_conj[k,s] * exp(-j 2*pi f_k n dt) * dt )
        alpha_k = (2.0 * (dJ_dT / norms) * np.conj(overlaps))[(slice(None),) + (None,) * mon_dummy.ndim] * w_conj
        alpha_re = mx.array(np.real(alpha_k).astype(np.float32))
        alpha_im = mx.array(np.imag(alpha_k).astype(np.float32))

        # Precompute time-varying adjoint monitor injection: shape (N_t, *mon_shape)
        # Re( (a_re + j a_im) * (cos_t + j sin_t) ) = a_re * cos_t - a_im * sin_t
        # where sin_t already holds -sin(2*pi*f*t)*dt
        adj_mon_src = mx.tensordot(cos_t, alpha_re, axes=([1], [0])) - mx.tensordot(sin_t, alpha_im, axes=([1], [0]))

        # ---------------------- BACKWARD / ADJOINT PASS ----------------------
        shapes = [
            (g.nx, g.ny),
            (g.nx, g.ny - 1),
            (g.nx - 1, g.ny),
            (g.nx, g.ny - 1),
            (g.nx - 1, g.ny),
            (g.nx - 2, g.ny - 2),
            (g.nx - 2, g.ny - 2),
        ]
        transpose = _make_compiled_adjoint_vjp
        if native:
            from .cpml_adjoint import metal_vjp
            transpose = metal_vjp
        vjp_step = transpose(ca_ez, cb_ez, ch_x, ch_y, c, inv_dx, inv_dy, shapes)

        bar_ez = mx.zeros(shapes[0], dtype=mx.float32)
        bar_hx = mx.zeros(shapes[1], dtype=mx.float32)
        bar_hy = mx.zeros(shapes[2], dtype=mx.float32)
        bar_psi_hx_y = mx.zeros(shapes[3], dtype=mx.float32)
        bar_psi_hy_x = mx.zeros(shapes[4], dtype=mx.float32)
        bar_psi_ez_x = mx.zeros(shapes[5], dtype=mx.float32)
        bar_psi_ez_y = mx.zeros(shapes[6], dtype=mx.float32)
        grad_eps_box = mx.zeros((w_box, h_box), dtype=mx.float32)

        mx.eval(adj_mon_src, bar_ez, grad_eps_box)
        t0_adj = time.perf_counter()

        for step in range(n_steps - 1, -1, -1):
            # Optional periodic checkpoint refresh for ultra-long runs
            if (step + 1) in checkpoints:
                ez_box, hx_box, hy_box = checkpoints[step + 1]

            # 1. Inject objective cotangent at monitor for Ez^{step+1}
            bar_ez = bar_ez.at[obj.x_slice, obj.y_slice].add(adj_mon_src[step])

            # 2. Undo any soft-source injection inside the box before reconstructing E_z^{step}
            ez_no_src = ez_box
            for rel_idx, wave_s, neg_scale_s in internal_box_sources:
                ez_no_src = ez_no_src.at[rel_idx].add(wave_s[step] * neg_scale_s)

            ez_prev_box, hx_box, hy_box = _reconstruct_interior_compiled(
                ez_no_src,
                hx_box,
                hy_box,
                hy_left_all[step],
                hy_right_all[step],
                hx_bot_all[step],
                hx_top_all[step],
                cb_box,
                dt,
                inv_dx,
                inv_dy,
            )

            # 3. Accumulate exact gradient contribution:
            #    - In "current" mode, Ez^{n+1} = Ez^n + (dt/eps)*(curl_H - J^n),
            #      so d(Ez^{n+1})/d(eps) = -(Ez^{n+1} - Ez^n) / eps.
            #    - In "additive" mode, Ez^{n+1} = Ez^n + (dt/eps)*curl_H + dt*J^n,
            #      so d(Ez^{n+1})/d(eps) = -(Ez_no_src - Ez^n) / eps.
            delta_ez = (ez_box - ez_prev_box) if self.source_mode == "current" else (ez_no_src - ez_prev_box)
            grad_eps_box = grad_eps_box - bar_ez[x0:x1, y0:y1] * delta_ez * inv_eps_box
            ez_box = ez_prev_box

            # 4. Backpropagate adjoint fields through exact linear transpose of Yee+CPML
            bar_ez, bar_hx, bar_hy, bar_psi_hx_y, bar_psi_hy_x, bar_psi_ez_x, bar_psi_ez_y = vjp_step(
                bar_ez, bar_hx, bar_hy, bar_psi_hx_y, bar_psi_hy_x, bar_psi_ez_x, bar_psi_ez_y
            )

            if step % self.eval_every == 0:
                mx.eval(
                    ez_box,
                    hx_box,
                    hy_box,
                    bar_ez,
                    bar_hx,
                    bar_hy,
                    bar_psi_hx_y,
                    bar_psi_hy_x,
                    bar_psi_ez_x,
                    bar_psi_ez_y,
                    grad_eps_box,
                )

        mx.eval(grad_eps_box)
        adj_time = time.perf_counter() - t0_adj

        boundary_bytes = int(
            hy_left_all.nbytes + hy_right_all.nbytes + hx_bot_all.nbytes + hx_top_all.nbytes
            + ez_box.nbytes + hx_box.nbytes + hy_box.nbytes
        )
        # Naive full-tape autodiff stores at least Ez, Hx, Hy (3 float32 grids) per step
        naive_volume_bytes = int(n_steps * g.nx * g.ny * 3 * 4)

        return AdjointResult2D(
            objective=objective_val,
            grad_eps_design=np.array(grad_eps_box, dtype=np.float64),
            overlaps=overlaps,
            transmissions=transmissions,
            forward_time_s=fwd_time,
            adjoint_time_s=adj_time,
            boundary_bytes=boundary_bytes,
            naive_volume_bytes=naive_volume_bytes,
            final_ez=np.array(ez, dtype=np.float32),
        )
