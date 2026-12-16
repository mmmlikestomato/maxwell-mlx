# Devlog 02 — Phase 2: Reverse-Reconstruction Adjoint, M3 Memory Wall & 90° Waveguide Bend

- **Date**: 2026-12-16
- **Phase**: Phase 2 (`fdtd/adjoint2d.py`, `core/modes.py`, `core/sources.py`, `opt/filters.py`)

## 1. What Was Built

- **`maxwell_mlx.fdtd.ReverseAdjointFDTD2D`**:
  - Boundary-recorded 4-strip reverse field reconstruction + compiled `mx.vjp` linear CPML transpose (`ModeOverlapObjective` with multi-frequency complex weights and optional `target_transmissions`).
- **`maxwell_mlx.core`**:
  - `solve_tmz_slab_mode`: exact 1D tridiagonal eigenmode solver (`scipy.linalg.eigh_tridiagonal`) for guided mode profiles and $n_{\text{eff}}$.
  - `UnidirectionalModeSource2D`: exact half-cell / half-step Huygens TFSF mode launcher (measured **38 dB** left-right isolation; **100.11%** passivity on $\varepsilon_r = 1000$ mirror).
- **`maxwell_mlx.opt`**:
  - Differentiable `conic_filter_2d`, `tanh_projection`, `density_to_eps`, and `binarization_metric`.

## 2. Gradient Verification & M3 Memory Wall Telemetry

All **12/12** unit tests pass in **2.16s** on Apple M3 Metal GPU:
- Reverse-Reconstruction Adjoint vs exact full-tape `mx.grad`: **< $10^{-5}$** relative error across all 144 design pixels.
- Single-pixel central finite differences (`delta=5e-2`): **$4.33 \times 10^{-4}$**; directional FD: **< $5 \times 10^{-4}$**.

### Real Apple M3 Peak Metal Memory (`256×256` grid, `184×184` design box)

Data archived in `benchmarks/phase2_memory_wall.json` and plotted in `docs/assets/phase2_memory_wall.png`:

| Time Steps ($N_t$) | Naive Full-Tape AD (MB) | Reverse-Reconstruction (MB) | Boundary Strips Only (MB) | Memory Reduction |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 104.2 | **88.2** | 0.67 | 1.2× |
| 200 | 152.9 | **88.4** | 0.95 | 1.7× |
| 400 | 251.2 | **89.1** | 1.51 | 2.8× |
| 800 | 446.9 | **90.7** | 2.63 | **4.9×** |
| 1600 | 838.3 *(extrap.)* | **93.0** | 4.88 | **9.0×** |

## 3. Flagship Showcase #1: Broadband 90° Silicon Photonic Waveguide Bend

Script: `examples/01_waveguide_bend_fdtd.py` (`128×128` grid, `44×44` freeform design region = 1,936 variables, 1050 steps, 3 wavelengths 1.50 / 1.55 / 1.60 μm, conic filter $R = 112\text{ nm}$, continuation $\beta \in \{2, 4, 8, 16, 32\}$):

- **Total wall time on Apple M3**: **30.0 seconds** for 100 full-wave forward + adjoint iterations (`fwd ≈ 92 ms`, `adj ≈ 181 ms`)
- **Initial transmission**: **14.15%**
- **Final continuous transmission**: **98.73%** (binarization **96.0%**)
- **Final HARD BINARY transmission**: **98.64%** (1.50 μm: **97.36%**, 1.55 μm: **99.45%**, 1.60 μm: **98.31%**)
- **Trajectory buffer**: **744.2 KB** vs **196.9 MB** naive volume tape (**264× smaller**)
- **Visuals**: `docs/assets/phase2_waveguide_bend_opt.gif` (966 KB) & `docs/assets/phase2_waveguide_bend_summary.png`

## 4. Three Real Engineering Pitfalls Caught & Fixed

1. **MLX zero-copy strided slice memory retention**: Our first benchmark showed reverse reconstruction climbing linearly to 432 MB because list-appended slices `hy[x0-1:x0, y0:y1]` pinned references to full 2D `hy` Metal buffers. Chunk-stacking every 32 steps into contiguous buffers dropped peak memory flat to ~90 MB.
2. **Bidirectional soft-source & near-field radiative Purcell cheating ($T > 100\%$)**: First a bidirectional $J_z$ source allowed $T = 130\%$; switching to `UnidirectionalModeSource2D` eliminated guided-mode feedback (`100.11%` mirror passivity), yet unconstrained `max T` still extracted radiative-mode Purcell gain ($127\%$ at 1.55 μm) when the design box sat $< 0.5\lambda_0$ from the source. Moving the arm to $0.96\,\mu\text{m}$ + target-matched quadratic loss $(T_k - 1)^2$ locked strictly passive broadband convergence at **98.64% hard binary**.
3. **Float32 finite-difference cancellation**: Checking single-pixel FD at $\delta = 10^{-3}$ yielded 3.4% noise purely from subtracting two $O(10^{-4})$ `float32` numbers differing by $10^{-9}$; testing $\delta \in \{10^{-3}, 5\times 10^{-3}, 2\times 10^{-2}, 5\times 10^{-2}\}$ showed textbook $1/\delta$ drop to $4.33\times 10^{-4}$, confirmed by `< 1e-5` exact match against full-tape `mx.grad`.

## 5. Next Up — Phase 3

Build `maxwell_mlx.pngf` (Precomputed Numerical Green Functions, *arXiv:2610.02821*):
- 2D FDFD sparse LU background precomputation (`float64` Apple Accelerate) + Woodbury low-rank update engine
- Verify PNGF vs full FDFD error `< 1e-9` and sub-millisecond iteration speed on M3
- Extend with **Nominal / Erosion / Dilation Min-Max Fabrication-Robust Optimization** + SVG/GDSII export
- Flagship Showcase #2: Seconds-level 50:50 power splitter design comparing standard vs ±20 nm etch-robust designs.
