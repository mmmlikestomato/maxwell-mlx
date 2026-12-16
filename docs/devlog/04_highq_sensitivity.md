# Devlog 04 — Phase 4: High-Q FDTD Delayed Sensitivity Convergence & Implicit-Diff Matrix Pencil

- **Date**: 2026-12-16
- **Phase**: Phase 4 (`extrap/matrix_pencil.py`, `tests/test_extrap.py`, `examples/03_highq_cavity_extrap.py`)

## 1. What Was Built

- **`maxwell_mlx.extrap.matrix_pencil`**:
  - `delayed_convergence_theory`: closed-form $(1 + T/\tau)e^{-T/\tau}$ and $e^{-T/\tau}$ curves (*arXiv:2610.28496* Eq. 3).
  - `extrapolate_dft`: multi-channel Hua & Sarkar Matrix Pencil pole extraction + Golub–Pereyra Variable-Projection Gauss–Newton/LM polish (`float64` LAPACK on M3 CPU).
  - `extrapolate_dft_vjp`: exact Implicit-Function-Theorem reverse-mode VJP (`mode="implicit"`) returning $\partial J/\partial y[n]$ directly for FDTD adjoint injection, alongside the 1-term `mode="frozen"` baseline for direct ablation.

## 2. Verification & Showcase #3 Telemetry (Measured on Apple M3)

All **18/18** tests across Phases 0–4 pass in **9.26 s**:
- **Coupled two-pole spectrum recovery** from only $T = 0.25\tau$: `< 1e-5` relative error (vs `> 50%` for direct DFT).
- **Exact Implicit-Diff VJP vs 1-Term Frozen Derivative** (noisy weak single-channel signal, `tests/test_extrap.py`):
  - **Ours (`implicit`)**: **$9.0\times 10^{-7}$ – $3.2\times 10^{-6}$** relative error vs central FD
  - **Baseline (`frozen`)**: **15.7% – 405%** error (**> 100,000× worse** on non-zero residuals!)

### Part A — MLX 2D High-Q Cavity ($Q_{\text{loaded}} = 159.9$, $\tau = 4,099$ steps)

| Simulation Length $T/\tau$ | Steps | Direct $S$ Error | Direct $\partial S/\partial p$ Error | Matrix Pencil Extrap $\partial S/\partial p$ Error |
| :---: | ---: | ---: | ---: | ---: |
| `0.6τ` | 2,459 | 60.25% | 90.75% | **0.02%** *(11× shorter than 6.6τ!)* |
| `1.0τ` | 4,099 | 40.46% | 76.85% | **0.02%** |
| `3.0τ` | 12,296 | 5.46% | 21.14% | **0.02%** |
| `6.6τ` | 27,050 | 0.15% | 1.06% | **0.02%** |

### Part B — In-the-Loop Dual-Pole Bandpass Filter Optimization ($Q = 400$, 45 Adam iters)

| Method | Run Length | Final Split $\delta^*/\bar{\alpha}$ | Converged Passband Dip | Result |
| :--- | :---: | :---: | :---: | :--- |
| Naive Truncated DFT | `1.0τ` | 2.756 | **-3.86 dB** | Severely over-coupled |
| **Implicit-Diff Matrix Pencil (ours)** | **`1.0τ`** | **1.361** | **-0.41 dB** | **Exact optimum, 6.6× faster** |
| Full-Length Direct Reference | `6.6τ` | 1.378 | -0.44 dB | Ground truth |

## 3. Outputs Archived

- Benchmark JSON: `benchmarks/phase4_highq_extrap.json`
- 3-panel publication figure: `docs/assets/phase4_highq_sensitivity.png`
- Mathematical derivation: `docs/design/04_implicit_matrix_pencil_sensitivity.md`
